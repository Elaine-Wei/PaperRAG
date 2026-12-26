"""Disk IO shared by the author adapter and the per-paper checkpoints."""

import json
import os
from pathlib import Path
import sys
import tempfile


def read_record(path, validate):
    """Validate decoded data before a hit. Never log the cached payload or its path."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("expected a cache record")
        return validate(record)
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, KeyError, RecursionError):
        print(f"[author] WARNING invalid cache: {path.name}", file=sys.stderr, flush=True)
        return None


def write_record(path, record):
    """Publish only a complete, flushed record, preserving a previous hit on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".author-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
