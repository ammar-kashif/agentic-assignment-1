from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict


def state_hash(s: str) -> str:
    """Return a short SHA-256 hex digest of *s* for trace deduplication."""
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


@dataclass
class TraceLogger:
    """Append-only JSONL logger for agent execution traces."""

    path: str
    state_id: str

    def log(self, rec: Dict[str, Any]) -> None:
        record = dict(rec)
        record.setdefault("ts", time.time())
        record.setdefault("state_id", self.state_id)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
