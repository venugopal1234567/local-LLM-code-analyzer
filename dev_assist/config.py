from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CONFIG_FILE = Path(".ragconfig.json")


@dataclass
class Config:
    db_path: str = ".ragdb"
    embed_model: str = "nomic-embed-text"
    llm_model: str = "qwen2.5-coder:7b"
    top_k: int = 5
    chunk_size: int = 1500
    chunk_overlap: int = 200
    max_file_size_mb: int = 5
    batch_size: int = 256
    last_index_path: str = ""  # set automatically by `index` command

    # ------------------------------------------------------------------ I/O

    def save(self, path: Path = CONFIG_FILE) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path = CONFIG_FILE) -> "Config":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text())
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})
