import json

import typer
from rich.console import Console

from ..config import Config

console = Console()


def run(
    db_path: str = typer.Option(".ragdb", help="ChromaDB storage directory"),
    embed_model: str = typer.Option("nomic-embed-text", help="Ollama embedding model"),
    llm_model: str = typer.Option("qwen2.5-coder:7b", help="Ollama LLM model"),
    top_k: int = typer.Option(5, help="Default RAG top-k chunks"),
    chunk_size: int = typer.Option(1500, help="Max chars per chunk"),
    chunk_overlap: int = typer.Option(200, help="Overlap chars between chunks"),
) -> None:
    """Initialize (or update) the workspace config file."""
    cfg = Config(
        db_path=db_path,
        embed_model=embed_model,
        llm_model=llm_model,
        top_k=top_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    cfg.save()
    console.print("[green]✓ .ragconfig.json written[/green]")
    console.print(json.dumps(cfg.__dict__, indent=2))
