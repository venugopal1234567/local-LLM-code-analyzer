from pathlib import Path

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from ..config import Config
from ..indexer import chunk_text, crawl
from ..retriever import get_collection

console = Console()


def run(
    path: str = typer.Argument(".", help="Directory to index (defaults to current dir)"),
    reindex: bool = typer.Option(
        False, "--reindex/--incremental",
        help="Full rebuild (--reindex) or skip unchanged files (--incremental, default)",
    ),
    collection_name: str = typer.Option("repo", help="Vector DB collection name"),
) -> None:
    """Index a directory into ChromaDB for RAG retrieval."""
    cfg = Config.load()
    root = Path(path)
    if not root.exists():
        console.print(f"[red]Path not found: {root.resolve()}[/red]")
        raise typer.Exit(1)

    client, collection = get_collection(cfg, collection_name)

    # ---- handle full rebuild
    if reindex:
        console.print("[yellow]Dropping existing index...[/yellow]")
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        _, collection = get_collection(cfg, collection_name)
        known_hashes: set[str] = set()
    else:
        # Build a set of "file::hash" keys that are already indexed
        try:
            existing = collection.get(include=["metadatas"])
            known_hashes = {
                f"{m['file']}::{m['hash']}"
                for m in existing["metadatas"]
                if m.get("hash")
            }
        except Exception:
            known_hashes = set()

    console.print(f"[cyan]Scanning [bold]{root.resolve()}[/bold]...[/cyan]")
    files = crawl(root, cfg.max_file_size_mb)
    console.print(f"Found [bold]{len(files)}[/bold] indexable files.")

    all_docs: list[str] = []
    all_ids: list[str] = []
    all_metas: list[dict] = []

    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), TaskProgressColumn(),
        console=console,
    ) as prog:
        task = prog.add_task("[green]Chunking files...", total=len(files))
        for rel_path, content, file_hash in files:
            prog.advance(task)
            if f"{rel_path}::{file_hash}" in known_hashes:
                continue  # skip unchanged files in incremental mode
            header = f"File: {rel_path}\n"
            for i, chunk in enumerate(chunk_text(header + content, cfg.chunk_size, cfg.chunk_overlap)):
                all_docs.append(chunk)
                all_ids.append(f"{rel_path}::chunk-{i}::{file_hash}")
                all_metas.append({"file": rel_path, "chunk": i, "hash": file_hash})

    if not all_docs:
        console.print("[yellow]Nothing new to index — all files are up to date.[/yellow]")
        return

    console.print(f"Embedding [bold]{len(all_docs)}[/bold] new chunks...")

    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), TaskProgressColumn(),
        console=console,
    ) as prog:
        task = prog.add_task("[green]Storing embeddings...", total=len(all_docs))
        for start in range(0, len(all_docs), cfg.batch_size):
            end = start + cfg.batch_size
            collection.upsert(
                documents=all_docs[start:end],
                ids=all_ids[start:end],
                metadatas=all_metas[start:end],
            )
            prog.advance(task, len(all_docs[start:end]))

    cfg.last_index_path = str(root.resolve())
    cfg.save()
    console.print(
        f"[green]✓ Indexed [bold]{len(all_docs)}[/bold] chunks "
        f"from [bold]{len(files)}[/bold] files.[/green]"
    )
