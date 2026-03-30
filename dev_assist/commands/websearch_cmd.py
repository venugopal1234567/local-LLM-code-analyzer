"""Standalone web-search command — search the web and get an AI-synthesized answer."""

from typing import Optional

import typer
from rich.console import Console

from ..config import Config
from ..llm import stream_response
from ..session import Session
from ..web_search import build_web_context, search

console = Console()

_SYSTEM_PROMPT = (
    "You are an expert AI assistant with access to live web search results. "
    "Synthesize the provided results into a comprehensive, well-structured answer. "
    "Cover the full picture: background context, current situation, key facts, different perspectives, and implications. "
    "Always cite sources with their URLs inline. "
    "Use markdown formatting: headers, bullet points, bold for key facts. "
    "Never truncate — give a complete, thorough answer. "
    "If results are insufficient or contradictory, clearly say so."
)


def run(
    query: str = typer.Argument(..., help="Search query"),
    max_results: int = typer.Option(6, help="Number of web results to fetch"),
    model: Optional[str] = typer.Option(None, help="LLM model to use"),
) -> None:
    """Search the web and get an AI-synthesized answer (no codebase needed)."""
    cfg = Config.load()
    llm_model = model or cfg.llm_model
    session = Session(config=cfg)

    console.print(f"\n[bold blue]🌐 Searching:[/bold blue] [dim]{query}[/dim]\n")
    results = search(query, max_results=max_results)

    if not results:
        console.print("[red]No results found. Check your internet connection or try a different query.[/red]")
        raise typer.Exit(1)

    fetched = sum(1 for r in results if r.get("full_text"))
    console.print(f"[dim]Found {len(results)} results · fetched full content from {fetched} pages — synthesizing...[/dim]\n")
    web_context = build_web_context(results)

    user_content = (
        f"Web search results for: {query}\n\n"
        f"{web_context}\n\n"
        f"Using the above search results, answer: {query}"
    )
    session.add("user", user_content)

    console.print("[bold cyan]Assistant:[/bold cyan] ", end="")
    for token in stream_response(llm_model, session.to_messages(_SYSTEM_PROMPT)):
        console.print(token, end="", highlight=False)
    console.print("\n")

    urls = [r.get("href", "") for r in results if r.get("href")]
    if urls:
        console.print("[bold dim]Sources:[/bold dim]")
        for url in urls[:max_results]:
            console.print(f"  [dim]· {url}[/dim]")
    console.print()
