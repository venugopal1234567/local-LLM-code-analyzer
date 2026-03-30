"""Interactive multi-turn chat with optional RAG context, web search, and inline fix mode."""

from typing import Optional

import typer
from rich.console import Console

from pathlib import Path

from ..config import Config
from ..llm import stream_response
from ..retriever import build_context, get_collection, query
from ..session import Session
from ..web_search import build_web_context, needs_web_search, search
from .fix_cmd import _resolve_file, execute_fix, is_fix_intent, is_referential

console = Console()

_SYSTEM_PROMPT = (
    "You are an expert AI assistant with deep knowledge across programming, science, current events, and general topics. "
    "You reason carefully and thoroughly before answering. "
    "When codebase context is provided, ground your answer in it — cite exact file paths and line numbers. "
    "When web search results are provided, synthesize them into a comprehensive, well-structured answer with source URLs. "
    "Give detailed, thorough answers — explain the full picture, include relevant background, examples, and implications. "
    "Use markdown formatting: headers, bullet points, code blocks where appropriate. "
    "Never cut your answer short. If you're uncertain, say so — never hallucinate facts."
)

_HELP = (
    "[dim]"
    "[bold]exit[/bold]/[bold]quit[/bold]  "
    "[bold]/clear[/bold] reset session  "
    "[bold]/sources[/bold] toggle sources  "
    "[bold]/model <name>[/bold] switch model  "
    "[bold]/fix <instruction>[/bold] force fix mode  "
    "[bold]/web <query>[/bold] web search"
    "[/dim]"
)


def run(
    rag: bool = typer.Option(True, help="Retrieve codebase context for each turn"),
    model: Optional[str] = typer.Option(None, help="LLM model to use"),
    collection_name: str = typer.Option("repo", help="Vector DB collection to query"),
    auto_fix: bool = typer.Option(True, help="Auto-detect fix intent and switch to fix mode"),
    auto_web: bool = typer.Option(True, help="Auto-detect when web search would help"),
) -> None:
    """
    Interactive chat session (fresh session every run).

    Combines local RAG codebase search + live web search + fix mode.
    Use [bold]/web[/bold] to force a web search, or it triggers automatically
    for queries about current events, versions, news, etc.
    """
    cfg = Config.load()
    session = Session(config=cfg)
    llm_model = model or cfg.llm_model
    show_sources = True

    collection = None
    if rag:
        try:
            _, collection = get_collection(cfg, collection_name)
        except Exception:
            pass

    console.print(
        f"\n[bold green]Dev Assistant[/bold green]  "
        f"model=[cyan]{llm_model}[/cyan]  rag=[cyan]{rag}[/cyan]  "
        f"auto-fix=[cyan]{auto_fix}[/cyan]  web=[cyan]{auto_web}[/cyan]  (fresh session)\n"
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

        # ---------------------------------------------------------------- explicit web search
        if raw.startswith("/web "):
            web_query = raw[5:].strip()
            _do_web_search_turn(web_query, session, llm_model, show_sources)
            continue

        # ---------------------------------------------------------------- fix mode
        force_fix = raw.startswith("/fix ")
        instruction = raw[5:].strip() if force_fix else raw

        if force_fix or (auto_fix and is_fix_intent(raw)):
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

        # ---------------------------------------------------------------- auto web search
        if auto_web and needs_web_search(raw):
            _do_web_search_turn(raw, session, llm_model, show_sources)
            continue

        # ---------------------------------------------------------------- normal RAG chat
        user_content = raw
        retrieved_metas: list[dict] = []

        if rag and collection is not None:
            docs, retrieved_metas = query(collection, raw, cfg.top_k)
            if docs:
                user_content = f"Codebase context:\n{build_context(docs, retrieved_metas)}\n\nQuestion: {raw}"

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


def _do_web_search_turn(
    query_str: str,
    session: Session,
    llm_model: str,
    show_sources: bool,
) -> None:
    """Run a web search, inject results as context, stream LLM answer."""
    console.print(f"\n[bold blue]🌐 Web search:[/bold blue] [dim]{query_str}[/dim]")
    results = search(query_str, max_results=6)

    if not results:
        console.print("[yellow]No web results found. Answering from training data.[/yellow]")
        web_context = ""
    else:
        fetched = sum(1 for r in results if r.get("full_text"))
        console.print(f"[dim]Found {len(results)} results · fetched full content from {fetched} pages[/dim]\n")
        web_context = build_web_context(results)

    if web_context:
        user_content = (
            f"Web search results for: {query_str}\n\n"
            f"{web_context}\n\n"
            f"Using the above search results, answer: {query_str}"
        )
    else:
        user_content = query_str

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
        console.print()
        return

    console.print()
    session.add("assistant", "".join(answer_parts))

    if show_sources and results:
        urls = [r.get("href", "") for r in results if r.get("href")][:5]
        if urls:
            console.print("[dim]  Sources:[/dim]")
            for url in urls:
                console.print(f"[dim]    · {url}[/dim]")

    console.print()
