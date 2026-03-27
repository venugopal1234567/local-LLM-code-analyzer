"""AI-powered single-file editor with backup and dry-run support."""

import re
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..config import Config
from ..llm import complete

console = Console()

_SYSTEM_PROMPT = (
    "You are a precise coding assistant. "
    "Apply the given instruction to the source file exactly as requested. "
    "Return ONLY the complete updated file content inside a fenced block:\n"
    "```updated\n"
    "<full file content here>\n"
    "```\n"
    "No explanations. No commentary. No other text outside the fence."
)

_FENCE_RE = re.compile(r"```updated\n(.*?)```", re.DOTALL)


def _extract(response: str) -> Optional[str]:
    m = _FENCE_RE.search(response)
    return m.group(1).strip("\n") if m else None


def run(
    path: str = typer.Argument(..., help="File to edit"),
    instruction: str = typer.Argument(..., help="Natural-language edit instruction"),
    backup: bool = typer.Option(True, help="Write .bak file before overwriting"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print result without writing"),
    model: Optional[str] = typer.Option(None, help="Override LLM model"),
) -> None:
    """Apply an AI-generated edit to a file."""
    cfg = Config.load()
    llm_model = model or cfg.llm_model
    fpath = Path(path)

    if not fpath.exists():
        console.print(f"[red]File not found: {fpath}[/red]")
        raise typer.Exit(1)

    original = fpath.read_text(encoding="utf-8", errors="ignore")
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"File: {fpath}\n"
                f"Instruction: {instruction}\n\n"
                f"```text\n{original}\n```"
            ),
        },
    ]

    console.print(f"[cyan]Editing [bold]{fpath}[/bold] with [bold]{llm_model}[/bold]...[/cyan]")
    response = complete(llm_model, messages)
    new_body = _extract(response)

    if new_body is None:
        console.print("[red]Model did not return a ```updated block. Raw response:[/red]")
        console.print(response)
        raise typer.Exit(1)

    if dry_run:
        console.print("[yellow]--- DRY RUN (no file written) ---[/yellow]")
        console.print(new_body)
        return

    if backup:
        bak = fpath.with_suffix(fpath.suffix + ".bak")
        bak.write_text(original, encoding="utf-8")
        console.print(f"[dim]Backup → {bak}[/dim]")

    fpath.write_text(new_body, encoding="utf-8")
    console.print(f"[green]✓ {fpath} updated.[/green]")
