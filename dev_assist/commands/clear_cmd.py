"""Clear one or all collections from the vector DB."""

from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Confirm
from rich.table import Table

import chromadb

from ..config import Config

console = Console()


def run(
    collection_name: Optional[str] = typer.Argument(
        None,
        help="Collection to delete. Omit to list all and optionally clear everything.",
    ),
    all_collections: bool = typer.Option(
        False, "--all", "-a",
        help="Delete every collection in the DB.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """
    Clear indexed data from the vector DB.

    Examples:\n
      python cli.py clear-index               # list collections\n
      python cli.py clear-index repo          # delete 'repo' collection\n
      python cli.py clear-index --all         # wipe everything\n
      python cli.py clear-index --all --yes   # wipe without prompt
    """
    cfg = Config.load()
    client = chromadb.PersistentClient(path=cfg.db_path)

    try:
        existing = client.list_collections()
    except Exception as exc:
        console.print(f"[red]Could not connect to DB at '{cfg.db_path}': {exc}[/red]")
        raise typer.Exit(1)

    if not existing:
        console.print("[yellow]No collections found in the index.[/yellow]")
        return

    # ---- list mode (no arguments given)
    if not collection_name and not all_collections:
        table = Table(title=f"Collections in {cfg.db_path}", show_lines=True)
        table.add_column("Name", style="cyan")
        table.add_column("Vectors", justify="right")
        for col in existing:
            c = client.get_collection(col.name)
            table.add_row(col.name, str(c.count()))
        console.print(table)
        console.print(
            "\n[dim]Run [bold]clear-index <name>[/bold] or "
            "[bold]clear-index --all[/bold] to delete.[/dim]"
        )
        return

    # ---- resolve target list
    if all_collections:
        targets = [col.name for col in existing]
        label = f"all {len(targets)} collection(s)"
    else:
        if not any(col.name == collection_name for col in existing):
            console.print(f"[red]Collection '{collection_name}' not found.[/red]")
            console.print(f"[dim]Available: {', '.join(c.name for c in existing)}[/dim]")
            raise typer.Exit(1)
        targets = [collection_name]
        label = f"collection '{collection_name}'"

    # ---- confirm
    console.print(f"[yellow]About to delete {label}.[/yellow]")
    if not yes and not Confirm.ask("Are you sure?", default=False):
        console.print("[dim]Aborted.[/dim]")
        return

    for name in targets:
        client.delete_collection(name)
        console.print(f"[green]✓ Deleted '{name}'[/green]")

    console.print(f"\n[bold green]Done. Run 'index <path>' to rebuild.[/bold green]")
