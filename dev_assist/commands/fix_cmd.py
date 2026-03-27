"""
RAG-powered autonomous fix command — two-pass architecture.

Pass 1 (Plan):   LLM reads all relevant files and decides WHAT to change per file.
Pass 2 (Edit):   One focused LLM call per file applies the specific change.

This is far more reliable than asking the LLM to produce all edited files in one
response — smaller models consistently fail that format.
"""

import re
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Confirm

from ..config import Config
from ..llm import complete, stream_response
from ..retriever import get_collection, query

console = Console()

# ------------------------------------------------------------------ prompts

_PLAN_PROMPT = (
    "You are a senior software engineer. "
    "You will receive a fix instruction and the full content of relevant files.\n\n"
    "Your job: decide which files need to change and exactly what to change in each.\n\n"
    "Output format — one entry per file that needs changes:\n"
    "CHANGE: <exact/relative/file/path>\n"
    "WHAT: <specific, concrete description of the change for this file>\n\n"
    "Rules:\n"
    "- Only list files that actually need changes\n"
    "- WHAT must be specific enough that another engineer could apply it without context\n"
    "- If no files need changes, output exactly: NO_CHANGES"
)

_EDIT_PROMPT = (
    "You are a precise coding assistant. "
    "Apply ONLY the described change to the file. "
    "Return the COMPLETE updated file inside:\n"
    "```updated\n"
    "<full file content>\n"
    "```\n"
    "No explanations. No other text. Never truncate with '...' or 'rest unchanged'."
)

_CHANGE_RE = re.compile(
    r"CHANGE:\s*(.+?)\s*\nWHAT:\s*(.+?)(?=\nCHANGE:|\Z)", re.DOTALL
)
_UPDATED_RE = re.compile(r"```updated\n(.*?)```", re.DOTALL)

# ------------------------------------------------------------------ intent detection

_FIX_VERBS = frozenset({
    "fix", "repair", "patch",
    "refactor", "rewrite", "restructure",
    "rename", "move", "extract", "split", "merge",
    "add", "implement", "create",
    "remove", "delete", "drop",
    "update", "change", "modify", "replace",
    "migrate", "convert", "upgrade",
    "optimize", "improve", "clean",
})

_REFERENTIAL_PATTERNS = [
    r"\b(fix|update|change|refactor|edit|apply|modify)\s+(it|that|them|those|these|this)\b",
    r"\b(those|these|the above|the shown|the listed)\s+(files?|issues?|bugs?|errors?|problems?)\b",
    r"\bapply\s+(the\s+)?(fix|changes?|suggestion|recommendations?)\b",
    r"\bmake\s+(those|these|the|it)\s+(changes?|fixes?|updates?|edits?)\b",
    r"\bcan\s+you\s+(fix|update|change|edit|refactor|apply)\b",
    r"\bgo\s+ahead\s+and\s+(fix|update|change|apply)\b",
    r"\bnow\s+(fix|update|apply|change)\b",
]


def is_fix_intent(text: str) -> bool:
    lower = text.strip().lower()
    first_word = lower.split()[0].rstrip(".,!?") if lower.split() else ""
    if first_word in _FIX_VERBS:
        return True
    for pattern in _REFERENTIAL_PATTERNS:
        if re.search(pattern, lower):
            return True
    words = set(re.findall(r"\b\w+\b", lower))
    return len(words & _FIX_VERBS) >= 2


def is_referential(text: str) -> bool:
    lower = text.strip().lower()
    return any(re.search(p, lower) for p in _REFERENTIAL_PATTERNS)


# ------------------------------------------------------------------ helpers

def _resolve_file(rel_path: str, search_roots: list[Path]) -> Optional[Path]:
    for root in search_roots:
        candidate = (root / rel_path).resolve()
        if candidate.exists():
            return candidate
    return None


def _parse_plan(plan_text: str) -> list[tuple[str, str]]:
    """Extract [(file_path, what_to_change), ...] from the plan response."""
    return [
        (path.strip(), what.strip().replace("\n", " "))
        for path, what in _CHANGE_RE.findall(plan_text)
    ]


def _extract_updated(response: str) -> Optional[str]:
    m = _UPDATED_RE.search(response)
    return m.group(1).strip("\n") if m else None


# ------------------------------------------------------------------ core engine

def execute_fix(
    instruction: str,
    cfg: Config,
    llm_model: str,
    collection_name: str = "repo",
    search_roots: Optional[list[Path]] = None,
    top_k: Optional[int] = None,
    backup: bool = True,
    dry_run: bool = False,
    yes: bool = False,
    preloaded_files: Optional[dict[str, str]] = None,
) -> None:
    """
    Two-pass fix engine used by both `fix` command and inline chat fix mode.

    Pass 1 — Planning: LLM reads all files and outputs what to change per file.
    Pass 2 — Editing:  One targeted LLM call per file applies the specific change.
    """
    k = top_k or cfg.top_k
    roots: list[Path] = list(search_roots or [])
    if cfg.last_index_path:
        roots.append(Path(cfg.last_index_path))
    roots.append(Path(".").resolve())

    # ---- Step 0: gather file contents
    if preloaded_files:
        file_contents = preloaded_files
    else:
        _, collection = get_collection(cfg, collection_name)
        docs, metas = query(collection, instruction, k)

        if not docs:
            console.print("[red]Index is empty. Run 'index <path>' first.[/red]")
            return

        unique_rels: list[str] = []
        seen: set[str] = set()
        for m in metas:
            fp = m.get("file", "")
            if fp and fp not in seen:
                seen.add(fp)
                unique_rels.append(fp)

        file_contents: dict[str, str] = {}
        for rel in unique_rels:
            fpath = _resolve_file(rel, roots)
            if fpath:
                try:
                    file_contents[rel] = fpath.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    pass
            if rel not in file_contents:
                chunks = [doc for doc, m in zip(docs, metas) if m.get("file") == rel]
                if chunks:
                    file_contents[rel] = "\n\n".join(chunks)

        if not file_contents:
            console.print("[red]Could not read any relevant files.[/red]")
            return

    console.print(
        f"[cyan]Files in scope ([bold]{len(file_contents)}[/bold]): "
        + ", ".join(file_contents.keys()) + "[/cyan]\n"
    )

    # ---- Pass 1: Planning
    console.print(f"[cyan]Pass 1/2 — Planning with [bold]{llm_model}[/bold]...[/cyan]\n")

    context = "\n\n---\n\n".join(
        f"FILE: {rel}\n```\n{content}\n```"
        for rel, content in file_contents.items()
    )
    plan_messages = [
        {"role": "system", "content": _PLAN_PROMPT},
        {"role": "user", "content": f"Instruction: {instruction}\n\nFiles:\n{context}"},
    ]

    plan_parts: list[str] = []
    for token in stream_response(llm_model, plan_messages):
        plan_parts.append(token)
        console.print(token, end="", highlight=False)
    console.print("\n")

    plan_text = "".join(plan_parts)

    if "NO_CHANGES" in plan_text.upper():
        console.print("[yellow]Model determined no changes are needed.[/yellow]")
        return

    change_plan = _parse_plan(plan_text)

    if not change_plan:
        console.print("[yellow]Could not parse a change plan from the response above.[/yellow]")
        return

    console.print(f"[bold]Plan: {len(change_plan)} file(s) to edit[/bold]")
    for rel, what in change_plan:
        console.print(f"  [cyan]· {rel}[/cyan]  [dim]{what[:80]}{'…' if len(what)>80 else ''}[/dim]")

    if not dry_run and not yes and not Confirm.ask("\nProceed with edits?", default=True):
        console.print("[yellow]Aborted.[/yellow]")
        return

    # ---- Pass 2: Execute one edit per file
    console.print(f"\n[cyan]Pass 2/2 — Applying edits...[/cyan]\n")
    applied = 0

    for rel, what in change_plan:
        # Resolve to a real path — plan may name a file not in our original set
        fpath = _resolve_file(rel, roots)
        if fpath is None:
            # Try finding it in the preloaded/collected files by fuzzy match
            match = next((r for r in file_contents if r.endswith(rel) or rel.endswith(r)), None)
            if match:
                fpath = _resolve_file(match, roots)
                rel = match

        if fpath is None:
            console.print(f"[red]Cannot locate: {rel} — skipped[/red]")
            continue

        original = file_contents.get(rel) or fpath.read_text(encoding="utf-8", errors="ignore")

        console.print(f"  [bold]Editing {rel}...[/bold]  [dim]{what[:60]}[/dim]")

        edit_messages = [
            {"role": "system", "content": _EDIT_PROMPT},
            {
                "role": "user",
                "content": (
                    f"File: {rel}\n"
                    f"Change to apply: {what}\n\n"
                    f"```text\n{original}\n```"
                ),
            },
        ]

        response = complete(llm_model, edit_messages)
        new_body = _extract_updated(response)

        if new_body is None:
            console.print(f"  [red]✗ Model did not return ```updated block for {rel}[/red]")
            console.print(f"  [dim]Raw: {response[:200]}[/dim]")
            continue

        if dry_run:
            console.print(f"  [yellow]DRY RUN — {rel}[/yellow]")
            console.print(new_body[:400] + ("\n  [dim]...truncated[/dim]" if len(new_body) > 400 else ""))
            continue

        if backup:
            bak = fpath.with_suffix(fpath.suffix + ".bak")
            bak.write_text(original, encoding="utf-8")
            console.print(f"  [dim]Backup → {bak}[/dim]")

        fpath.write_text(new_body, encoding="utf-8")
        console.print(f"  [green]✓ {rel}[/green]")
        applied += 1

    if not dry_run:
        console.print(f"\n[bold green]Done. {applied}/{len(change_plan)} file(s) updated.[/bold green]")


# ------------------------------------------------------------------ CLI command

def run(
    instruction: str = typer.Argument(..., help="Describe the fix or change in plain English"),
    top_k: Optional[int] = typer.Option(None, help="Override RAG top-k chunks"),
    model: Optional[str] = typer.Option(None, help="Override LLM model"),
    backup: bool = typer.Option(True, help="Write .bak before overwriting each file"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show planned changes without writing"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
    collection_name: str = typer.Option("repo", help="Vector DB collection to search"),
    path: Optional[str] = typer.Option(None, "--path", help="Project root (defaults to last indexed path)"),
) -> None:
    """
    Find relevant code via RAG and apply AI-generated fixes across files.

    Uses a two-pass approach: first plans what to change per file, then applies
    one focused edit per file — far more reliable than single-pass generation.

    Examples:\n
      python cli.py fix "fix the DB connection pool exhaustion"\n
      python cli.py fix "rename user_id to userId in all models"\n
      python cli.py fix "add error handling to all async functions" --dry-run
    """
    cfg = Config.load()
    roots = [Path(path).resolve()] if path else []
    execute_fix(
        instruction=instruction,
        cfg=cfg,
        llm_model=model or cfg.llm_model,
        collection_name=collection_name,
        search_roots=roots,
        top_k=top_k,
        backup=backup,
        dry_run=dry_run,
        yes=yes,
    )
