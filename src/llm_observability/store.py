"""Append-only JSONL store for logged LLM calls.

Each record is one traced call: prompt, completion, token counts,
latency, cost estimate, trace/span ids, and the window it belongs to
(``baseline`` or ``current``). The demo writes here; drift detection
and the charts read from here, so every reported number traces back
to a real logged call.
"""

from __future__ import annotations

import json
from pathlib import Path


def append_call(path: str | Path, record: dict) -> None:
    """Append one call record (a JSON object) to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_calls(path: str | Path) -> list[dict]:
    """Read all call records from a JSONL file (empty list if missing)."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def calls_in_window(records: list[dict], window: str) -> list[dict]:
    """Filter call records to one window (``baseline`` / ``current``)."""
    return [r for r in records if r.get("window") == window]
