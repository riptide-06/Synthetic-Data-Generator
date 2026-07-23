"""
JSONL writer. One validated Record per line.
"""

from __future__ import annotations

import json
import os
from typing import Iterable

from .schema import Record


def write_jsonl(records: Iterable[Record], path: str) -> int:
    """
    Write records to `path` as JSON Lines. Each record is validated again at
    write time (defense in depth). Returns the number of rows written.
    """
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            rec.validate()  # never write an invalid row, even if a caller skipped it
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count
