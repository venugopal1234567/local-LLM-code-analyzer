"""File crawler, text chunker, and hash utilities for the RAG indexer."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants

IGNORE_DIRS: frozenset[str] = frozenset({
    ".git", "__pycache__", "node_modules", "dist", "build",
    ".idea", ".vscode", ".venv", ".ragdb", ".next", "target",
    "vendor", ".tox", "coverage", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "htmlcov", "site-packages",
})

BINARY_EXTS: frozenset[str] = frozenset({
    ".pyc", ".pyo", ".log", ".lock", ".env", ".DS_Store",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".ico",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".rar",
    ".sqlite3", ".db", ".bin", ".exe", ".whl", ".so", ".dylib",
    ".class", ".jar", ".war",
})

CODE_EXTS: frozenset[str] = frozenset({
    ".py", ".go", ".rs", ".ts", ".tsx", ".js", ".jsx",
    ".java", ".cs", ".php", ".rb", ".kt", ".c", ".cpp",
    ".h", ".hpp", ".sql", ".yaml", ".yml", ".json", ".toml",
    ".md", ".txt", ".sh", ".bash", ".zsh", ".fish",
    ".html", ".css", ".scss", ".sass", ".less",
    ".vue", ".svelte", ".astro",
    ".proto", ".graphql", ".gql",
    ".tf", ".hcl", ".bicep",
    ".dockerfile", ".makefile", ".mk",
    ".ini", ".cfg", ".conf", ".env.example",
})

# ------------------------------------------------------------------ types

FileRecord = Tuple[str, str, str]  # (rel_path, content, md5)


# ------------------------------------------------------------------ helpers

def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ public API

def crawl(root: Path, max_file_size_mb: int = 5) -> List[FileRecord]:
    """
    Walk *root* and return (rel_path, utf-8 content, md5) for every
    indexable source file.  Skips binaries, ignored dirs, and oversized files.
    """
    root = root.resolve()
    limit = max_file_size_mb * 1024 * 1024
    results: List[FileRecord] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            # Dockerfiles / Makefiles have no extension
            name_lower = fname.lower()
            is_named_code = name_lower in {"dockerfile", "makefile", "gemfile", "procfile"}
            if ext in BINARY_EXTS:
                continue
            if not is_named_code and ext not in CODE_EXTS:
                continue
            try:
                if fpath.stat().st_size > limit:
                    logger.debug("Skipping oversized file: %s", fpath)
                    continue
                content = fpath.read_text(encoding="utf-8", errors="ignore")
                rel = str(fpath.relative_to(root))
                results.append((rel, content, _md5(fpath)))
            except Exception as exc:
                logger.warning("Cannot read %s: %s", fpath, exc)

    return results


def chunk_text(text: str, max_chars: int = 1500, overlap: int = 200) -> List[str]:
    """
    Split *text* into overlapping chunks on line boundaries.

    - Each chunk is at most *max_chars* characters.
    - Consecutive chunks share *overlap* characters for context continuity.
    """
    lines = text.splitlines(keepends=True)
    chunks: List[str] = []
    buf = ""

    for line in lines:
        if len(buf) + len(line) > max_chars and buf:
            chunks.append(buf.rstrip())
            # Carry the tail of the previous chunk into the next one
            buf = buf[max(0, len(buf) - overlap):] + line
        else:
            buf += line

    if buf.strip():
        chunks.append(buf.rstrip())

    return chunks or [text[:max_chars]]
