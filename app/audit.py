"""One line per request, so any answer can be traced back later."""

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def record(path: Path, note: str, entry: dict[str, Any]) -> str:
    """Append the entry and return its id. The note is stored only as a fingerprint."""
    request_id = uuid.uuid4().hex
    line = {
        "id": request_id,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "note_sha256": hashlib.sha256(note.encode()).hexdigest(),
        **entry,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(line) + "\n")
    return request_id
