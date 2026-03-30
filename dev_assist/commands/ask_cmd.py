from typing import Optional

import typer
from rich.console import Console

from ..config import Config
from ..llm import stream_response
from ..retriever import build_context, get_collection, query
from ..session import Session

console = Console()

_SYSTEM_PROMPT = (
    "You are an expert software engineer with deep knowledge of software architecture, design patterns, "
    "and best practices across all languages. "
    "You are analyzing a specific codebase — reason step-by-step about the provided context before answering. "
    "Always cite exact file paths and relevant line ranges. "
    "Give thorough, detailed explanations — cover how the code works, why it's designed that way, "
    "potential issues, edge cases, and improvement opportunities. "
    "Use markdown formatting with headers and code blocks. Never truncate your answer."
)


def run(
    question: str = typer.Argument(..., help="Question about the indexed codebase"),
    top_k: Optional[int] = typer.Option(None, help="Override number of retrieved chunks"),
    model: Optional[str] = typer.Option(None, help="Override LLM model"),
    show_sources: bool = typer.Option(True, help="Print source file list after answer"),
    collection_name: str = typer.Option("repo", help="Vector DB collection to query"),
) -> None:
    """Single-shot RAG question over the indexed codebase."""
    cfg = Config.load()
    session = Session(config=cfg)
    llm_model = model or cfg.llm_model
    k = top_k or cfg.top_k

    _, collection = get_collection(cfg, collection_name)
    docs, metas = query(collection, question, k)

    if not docs:
        console.print("[red]Index is empty. Run 'index <path>' first.[/red]")
        raise typer.Exit(1)

    context = build_context(docs, metas)
    session.add("user", f"Context:\n{context}\n\nQuestion: {question}")

    console.print(f"\n[bold cyan]Assistant:[/bold cyan] ", end="")
    for token in stream_response(llm_model, session.to_messages(_SYSTEM_PROMPT)):
        console.print(token, end="", highlight=False)
    console.print()

    if show_sources:
        seen: set[str] = set()
        unique = [m["file"] for m in metas if m.get("file") and m["file"] not in seen and not seen.add(m["file"])]  # type: ignore[func-returns-value]
        if unique:
            console.print("\n[bold dim]Sources:[/bold dim]")
            for fp in unique:
                console.print(f"  [dim]· {fp}[/dim]")
