#!/usr/bin/env python3
"""
dev-assist — Local AI coding assistant (Ollama + ChromaDB RAG)

Usage:
    python cli.py init
    python cli.py index /path/to/project
    python cli.py index /path/to/project --reindex
    python cli.py ask "How does authentication work?"
    python cli.py chat
    python cli.py review-diff --staged
    python cli.py edit-file src/main.py "add type hints to all functions"
"""

import logging

import typer

from dev_assist.commands import (
    ask_cmd,
    chat_cmd,
    clear_cmd,
    edit_cmd,
    fix_cmd,
    index_cmd,
    init_cmd,
    review_cmd,
    scan_cmd,
    websearch_cmd,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

app = typer.Typer(
    name="dev-assist",
    help="Local AI coding assistant — Ollama + ChromaDB RAG",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)

app.command("init")(init_cmd.run)
app.command("index")(index_cmd.run)
app.command("ask")(ask_cmd.run)
app.command("chat")(chat_cmd.run)
app.command("fix")(fix_cmd.run)
app.command("scan")(scan_cmd.run)
app.command("clear-index")(clear_cmd.run)
app.command("review-diff")(review_cmd.run)
app.command("edit-file")(edit_cmd.run)
app.command("web-search")(websearch_cmd.run)

if __name__ == "__main__":
    app()
