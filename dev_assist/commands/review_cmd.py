"""Git diff review command — acts as a senior PR reviewer."""

import subprocess
from typing import Optional

import typer
from rich.console import Console

from ..config import Config
from ..llm import stream_response

console = Console()

_SYSTEM_PROMPT = (
    "You are an expert code reviewer conducting a pull-request review.\n\n"
    "Structure your review as:\n"
    "**Summary** — what changed and inferred intent\n"
    "**Bugs / Logic issues** — concrete problems with file:line references where possible\n"
    "**Security** — injection risks, exposed secrets, unsafe operations\n"
    "**Style / Maintainability** — readability, naming, complexity, test coverage\n"
    "**Verdict** — one of: ✅ LGTM | 🔶 Needs minor changes | 🔴 Blocking issues\n\n"
    "Be specific and direct. Use bullet points. No filler sentences."
)


def run(
    model: Optional[str] = typer.Option(None, help="Override LLM model"),
    staged: bool = typer.Option(False, "--staged", help="Review only staged changes"),
    base: Optional[str] = typer.Option(
        None, "--base", help="Compare current HEAD against this branch/commit"
    ),
) -> None:
    """Review the current git diff like a senior engineer."""
    cfg = Config.load()
    llm_model = model or cfg.llm_model

    if base:
        cmd = ["git", "diff", "--unified=5", base, "HEAD"]
    elif staged:
        cmd = ["git", "diff", "--staged", "--unified=5"]
    else:
        cmd = ["git", "diff", "--unified=5"]

    try:
        diff = subprocess.run(
            cmd, check=True, capture_output=True, text=True
        ).stdout
    except FileNotFoundError:
        console.print("[red]git not found in PATH.[/red]")
        raise typer.Exit(1)
    except subprocess.CalledProcessError as exc:
        console.print(f"[red]git diff failed: {exc.stderr.strip()}[/red]")
        raise typer.Exit(1)

    if not diff.strip():
        console.print("[yellow]No changes to review.[/yellow]")
        raise typer.Exit(0)

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"```diff\n{diff}\n```"},
    ]

    console.print(f"[cyan]Reviewing with [bold]{llm_model}[/bold]...[/cyan]\n")
    for token in stream_response(llm_model, messages):
        console.print(token, end="", highlight=False)
    console.print()
