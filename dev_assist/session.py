"""In-memory session — always fresh on each CLI invocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .config import Config


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str


@dataclass
class Session:
    """
    Holds per-run conversation state.
    No persistence — every new process starts a clean session.
    """

    config: Config
    history: List[Message] = field(default_factory=list)
    # Last files surfaced by RAG — reused when user says "fix that" / "update those"
    last_rag_files: dict = field(default_factory=dict)   # {rel_path: full_content}
    last_rag_metas: List[dict] = field(default_factory=list)

    # ----------------------------------------------------------------- API

    def add(self, role: str, content: str) -> None:
        self.history.append(Message(role=role, content=content))

    def set_rag_context(self, files: dict, metas: List[dict]) -> None:
        """Called after every RAG retrieval so follow-up fix requests can reuse it."""
        self.last_rag_files = files
        self.last_rag_metas = metas

    def clear(self) -> None:
        self.history.clear()
        self.last_rag_files.clear()
        self.last_rag_metas.clear()

    def to_messages(self, system_prompt: str) -> List[dict]:
        msgs: List[dict] = [{"role": "system", "content": system_prompt}]
        msgs += [{"role": m.role, "content": m.content} for m in self.history]
        return msgs

    @property
    def turn_count(self) -> int:
        return sum(1 for m in self.history if m.role == "user")
