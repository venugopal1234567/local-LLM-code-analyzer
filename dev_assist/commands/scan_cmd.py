"""
Full-codebase scan command.

Iterates through EVERY indexed file (not just top-k), runs the LLM over
each one, and aggregates findings into a structured report.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.rule import Rule

from ..config import Config
from ..llm import complete
from ..retriever import get_all_files, get_collection

console = Console()

# Scoped system prompts per analysis type
_PROMPTS: dict[str, str] = {
    "bugs": (
        "You are a senior engineer doing a code review for bugs.\n"
        "Analyse the given file and list ONLY real bugs, logic errors, or crash risks.\n"
        "For each issue output:\n"
        "  BUG: <one-line description>\n"
        "  LINE: <line number or range if known>\n"
        "  REASON: <why this is a bug>\n"
        "  FIX: <concrete fix suggestion>\n"
        "If the file has no bugs, output: NO_ISSUES\n"
        "Do not mention style, formatting, or future improvements — bugs only."
    ),
    "security": (
        "You are a security engineer auditing code.\n"
        "Analyse the given file for security vulnerabilities (injection, secrets, auth bypass, "
        "insecure deserialization, path traversal, race conditions, etc.).\n"
        "For each issue output:\n"
        "  VULN: <one-line description>\n"
        "  SEVERITY: critical | high | medium | low\n"
        "  LINE: <line number or range if known>\n"
        "  REASON: <why this is a vulnerability>\n"
        "  FIX: <concrete remediation>\n"
        "If the file has no issues, output: NO_ISSUES"
    ),
    "performance": (
        "You are a performance engineer reviewing code.\n"
        "Analyse the given file for performance issues (N+1 queries, blocking I/O in async context, "
        "unnecessary allocations, missing indexes, inefficient loops, etc.).\n"
        "For each issue output:\n"
        "  PERF: <one-line description>\n"
        "  LINE: <line number or range if known>\n"
        "  IMPACT: high | medium | low\n"
        "  REASON: <why this hurts performance>\n"
        "  FIX: <concrete fix>\n"
        "If the file has no issues, output: NO_ISSUES"
    ),
    "all": (
        "You are a senior engineer doing a comprehensive code review.\n"
        "Analyse the given file and report ALL of the following:\n"
        "  1. Bugs and logic errors\n"
        "  2. Security vulnerabilities\n"
        "  3. Performance issues\n\n"
        "For each finding output:\n"
        "  ISSUE: <one-line description>\n"
        "  TYPE: bug | security | performance\n"
        "  SEVERITY: critical | high | medium | low\n"
        "  LINE: <line number or range if known>\n"
        "  REASON: <why this is a problem>\n"
        "  FIX: <concrete fix>\n\n"
        "If the file has no issues at all, output: NO_ISSUES\n"
        "Do not mention style or cosmetic improvements."
    ),
}


def _parse_issue_count(text: str) -> int:
    """Count distinct ISSUE:/BUG:/VULN:/PERF: lines in LLM output."""
    count = 0
    for line in text.splitlines():
        l = line.strip().upper()
        if any(l.startswith(prefix) for prefix in ("ISSUE:", "BUG:", "VULN:", "PERF:")):
            count += 1
    return count


def run(
    mode: str = typer.Option(
        "bugs",
        "--mode", "-m",
        help="What to scan for: bugs | security | performance | all",
    ),
    model: Optional[str] = typer.Option(None, help="Override LLM model"),
    collection_name: str = typer.Option("repo", help="Vector DB collection to scan"),
    output: Optional[str] = typer.Option(
        None, "--output", "-o",
        help="Save full report to this file (e.g. report.md)",
    ),
    skip_empty: bool = typer.Option(True, help="Hide files with NO_ISSUES from output"),
    max_files: Optional[int] = typer.Option(
        None, "--max-files",
        help="Limit scan to N files (useful for large repos — scan most recently changed first)",
    ),
) -> None:
    """
    Scan every indexed file for bugs, security issues, or performance problems.

    Unlike 'ask', this reads ALL files — not just the top-k most similar ones.
    Results are streamed per-file and optionally saved to a Markdown report.

    Examples:\n
      python cli.py scan\n
      python cli.py scan --mode security\n
      python cli.py scan --mode all --output report.md\n
      python cli.py scan --mode bugs --max-files 20
    """
    if mode not in _PROMPTS:
        console.print(f"[red]Unknown mode '{mode}'. Choose: {', '.join(_PROMPTS)}[/red]")
        raise typer.Exit(1)

    cfg = Config.load()
    llm_model = model or cfg.llm_model
    system_prompt = _PROMPTS[mode]

    _, collection = get_collection(cfg, collection_name)
    all_files = get_all_files(collection)

    if not all_files:
        console.print("[red]Index is empty. Run 'index <path>' first.[/red]")
        raise typer.Exit(1)

    file_list = list(all_files.items())
    if max_files:
        file_list = file_list[:max_files]

    total = len(file_list)
    console.print(
        f"\n[bold]Scanning [cyan]{total}[/cyan] files  "
        f"mode=[cyan]{mode}[/cyan]  model=[cyan]{llm_model}[/cyan][/bold]\n"
    )

    findings: list[dict] = []   # {file, issues_count, report}
    total_issues = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
        transient=True,   # clears progress bar after done
    ) as prog:
        task = prog.add_task("Analysing...", total=total)

        for rel_path, content in file_list:
            prog.update(task, description=f"[cyan]{rel_path}[/cyan]")

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"File: {rel_path}\n\n```\n{content}\n```"},
            ]

            try:
                response = complete(llm_model, messages)
            except Exception as exc:
                response = f"ERROR: LLM call failed — {exc}"

            count = _parse_issue_count(response)
            total_issues += count
            has_issues = count > 0 or "NO_ISSUES" not in response.upper()

            findings.append({
                "file": rel_path,
                "issues": count,
                "report": response.strip(),
                "has_issues": has_issues,
            })
            prog.advance(task)

    # ---------------------------------------------------------------- print results
    console.print(Rule(f"[bold]Scan Results — {total_issues} issues across {total} files[/bold]"))

    files_with_issues = [f for f in findings if f["has_issues"]]
    files_clean = [f for f in findings if not f["has_issues"]]

    if not files_with_issues:
        console.print("\n[bold green]✓ No issues found.[/bold green]")
    else:
        for f in files_with_issues:
            console.print(f"\n[bold yellow]■ {f['file']}[/bold yellow]"
                          + (f"  [red]({f['issues']} issues)[/red]" if f["issues"] else ""))
            console.print(f["report"])
            console.print()

    if files_clean and not skip_empty:
        console.print(Rule("[dim]Clean files[/dim]"))
        for f in files_clean:
            console.print(f"  [green]✓[/green] [dim]{f['file']}[/dim]")

    console.print(Rule())
    console.print(
        f"[bold]Summary:[/bold] "
        f"[red]{len(files_with_issues)} files with issues[/red]  "
        f"[green]{len(files_clean)} clean[/green]  "
        f"[cyan]{total_issues} total findings[/cyan]"
    )

    # ---------------------------------------------------------------- save report
    if output:
        _write_report(output, mode, llm_model, findings, total_issues)
        console.print(f"\n[green]✓ Report saved → {output}[/green]")


def _write_report(
    output: str,
    mode: str,
    model: str,
    findings: list[dict],
    total_issues: int,
) -> None:
    lines = [
        f"# Code Scan Report",
        f"",
        f"- **Mode:** {mode}",
        f"- **Model:** {model}",
        f"- **Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Total issues:** {total_issues}",
        f"- **Files scanned:** {len(findings)}",
        f"",
        "---",
        "",
    ]
    for f in findings:
        if f["has_issues"]:
            lines += [
                f"## `{f['file']}`",
                "",
                f["report"],
                "",
                "---",
                "",
            ]
    clean = [f["file"] for f in findings if not f["has_issues"]]
    if clean:
        lines += ["## Clean files", ""]
        lines += [f"- `{fp}`" for fp in clean]

    Path(output).write_text("\n".join(lines), encoding="utf-8")
