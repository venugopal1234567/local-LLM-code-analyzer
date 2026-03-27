"""Interactive multi-turn chat with optional RAG context and inline fix mode."""

from typing import Optional

import typer
from rich.console import Console

from pathlib import Path

from ..config import Config
from ..llm import stream_response
from ..retriever import build_context, get_collection, query
from ..session import Session
from .fix_cmd import _resolve_file, execute_fix, is_fix_intent, is_referential

console = Console()

_SYSTEM_PROMPT = (
    "You are a local coding assistant. "
    "When codebase context is provided, prioritize it over general knowledge. "
    "Give concrete, actionable answers with exact file paths and code snippets. "
    "Be concise."
)

_HELP = (
    "[dim]"
    "[bold]exit[/bold] quit  "
    "[bold]/clear[/bold] reset session  "
    "[bold]/sources[/bold] toggle sources  "
    "[bold]/model <name>[/bold] switch model  "
    "[bold]/fix <instruction>[/bold] force fix mode"
    "[/dim]"
)


def run(
    rag: bool = typer.Option(True, help="Retrieve codebase context for each turn"),
    model: Optional[str] = typer.Option(None, help="LLM model to use"),
    collection_name: str = typer.Option("repo", help="Vector DB collection to query"),
    auto_fix: bool = typer.Option(True, help="Auto-detect fix intent and switch to fix mode"),
) -> None:
    """
    Interactive chat session (fresh session every run).

    Automatically detects when you're asking for a code change and switches
    to fix mode — reading full files, applying edits, and asking for confirmation.

    Use [bold]/fix[/bold] to force fix mode on any message.
    """
    cfg = Config.load()
    session = Session(config=cfg)
    llm_model = model or cfg.llm_model
    show_sources = True

    collection = None
    if rag:
        _, collection = get_collection(cfg, collection_name)

    console.print(
        f"\n[bold green]Dev Assistant[/bold green]  "
        f"model=[cyan]{llm_model}[/cyan]  rag=[cyan]{rag}[/cyan]  "
        f"auto-fix=[cyan]{auto_fix}[/cyan]  (fresh session)\n"
    )
    console.print(_HELP + "\n")

    while True:
        try:
            raw = console.input("[bold magenta]You[/bold magenta]: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not raw:
            continue

        # ---------------------------------------------------------------- built-in commands
        if raw.lower() in {"exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            break

        if raw == "/clear":
            session.clear()
            console.print("[yellow]Session cleared.[/yellow]")
            continue

        if raw == "/sources":
            show_sources = not show_sources
            console.print(f"[yellow]Sources: {'on' if show_sources else 'off'}[/yellow]")
            continue

        if raw.startswith("/model "):
            llm_model = raw.split(maxsplit=1)[1].strip()
            console.print(f"[yellow]Model → {llm_model}[/yellow]")
            continue

        # ---------------------------------------------------------------- fix mode
        # Explicit: /fix <instruction>
        # Auto:     message starts with a mutation verb or contains 2+ fix verbs
        force_fix = raw.startswith("/fix ")
        instruction = raw[5:].strip() if force_fix else raw

        if force_fix or (auto_fix and is_fix_intent(raw)):
            # If message refers to previously shown files, reuse them directly
            # e.g. "can you update those files?" after a RAG response
            use_preloaded = (
                not force_fix
                and is_referential(raw)
                and session.last_rag_files
            )

            if use_preloaded:
                console.print(
                    f"\n[bold yellow]⚡ Fix mode[/bold yellow] — "
                    f"using [cyan]{len(session.last_rag_files)}[/cyan] files from last response\n"
                )
            else:
                console.print(
                    f"\n[bold yellow]⚡ Fix mode[/bold yellow] — "
                    f"{'explicit /fix' if force_fix else 'intent detected'}\n"
                )

            execute_fix(
                instruction=instruction,
                cfg=cfg,
                llm_model=llm_model,
                collection_name=collection_name,
                preloaded_files=session.last_rag_files if use_preloaded else None,
            )
            console.print()
            continue

        # ---------------------------------------------------------------- normal RAG chat
        user_content = raw
        retrieved_metas: list[dict] = []

        if rag and collection is not None:
            docs, retrieved_metas = query(collection, raw, cfg.top_k)
            if docs:
                user_content = f"Context:\n{build_context(docs, retrieved_metas)}\n\nQuestion: {raw}"

                # Cache full file contents so a follow-up "fix those" works instantly
                roots = [Path(cfg.last_index_path)] if cfg.last_index_path else [Path(".")]
                full_files: dict[str, str] = {}
                seen_fps: set[str] = set()
                for m in retrieved_metas:
                    fp = m.get("file", "")
                    if fp and fp not in seen_fps:
                        seen_fps.add(fp)
                        fpath = _resolve_file(fp, roots)
                        if fpath:
                            try:
                                full_files[fp] = fpath.read_text(encoding="utf-8", errors="ignore")
                            except Exception:
                                pass
                if full_files:
                    session.set_rag_context(full_files, retrieved_metas)

        session.add("user", user_content)

        console.print("[bold cyan]Assistant:[/bold cyan] ", end="")
        answer_parts: list[str] = []
        try:
            for token in stream_response(llm_model, session.to_messages(_SYSTEM_PROMPT)):
                answer_parts.append(token)
                console.print(token, end="", highlight=False)
        except Exception as exc:
            console.print(f"\n[red]LLM error: {exc}[/red]")
            session.history.pop()
            continue

        console.print()
        session.add("assistant", "".join(answer_parts))

        if show_sources and retrieved_metas:
            seen: set[str] = set()
            sources = [
                m["file"] for m in retrieved_metas
                if m.get("file") and m["file"] not in seen and not seen.add(m["file"])  # type: ignore[func-returns-value]
            ]
            if sources:
                console.print(f"[dim]  · {' · '.join(sources[:6])}[/dim]")

        console.print()
