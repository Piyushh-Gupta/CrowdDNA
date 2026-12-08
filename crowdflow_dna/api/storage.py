"""Bound work and storage without pruning preexisting user artifacts."""

from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import time
from uuid import UUID

_MIB = 1024**2


def artifact_id(kind: str, value: str) -> str:
    """Accept bounded legacy job IDs and canonical live UUIDs."""
    if kind == "live":
        return str(UUID(value))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ValueError("Invalid job identifier.")
    return value


class StorageLimitError(RuntimeError):
    """Raised when reserving room for a new operation fails."""


def artifact_roots() -> dict[str, Path]:
    """Return configured roots for governed job and recording artifacts."""
    return {
        "job": Path(os.environ.get("CROWDDNA_JOBS_DIR", "data/jobs")).resolve(),
        "live": Path(os.environ.get("CROWDDNA_LIVE_RECORDING_ROOT", "data/live")).resolve(),
    }


def _tree_bytes(root: Path) -> int:
    total = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        dirs[:] = [name for name in dirs if not (base / name).is_symlink()]
        for name in files:
            path = base / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except FileNotFoundError:
                continue
    return total


def _existing(path: Path) -> Path:
    return next((item for item in (path, *path.parents) if item.exists()), Path.cwd())


def storage_status() -> dict[str, int]:
    """Provide aggregate managed usage and conservative free-space information."""
    roots = artifact_roots()
    return {
        "used_bytes": sum(_tree_bytes(path) for path in roots.values()),
        "quota_bytes": int(os.getenv("CROWDDNA_STORAGE_QUOTA_MIB", "20480")) * _MIB,
        "available_bytes": min(shutil.disk_usage(_existing(root)).free for root in roots.values()),
        "minimum_free_bytes": int(os.getenv("CROWDDNA_STORAGE_MIN_FREE_MIB", "512")) * _MIB,
    }


def check_storage(reserve: int) -> None:
    """Reject admission when protected volumes cannot accommodate a reservation."""
    figures = storage_status()
    if (
        figures["used_bytes"] + reserve > figures["quota_bytes"]
        or figures["available_bytes"] - reserve < figures["minimum_free_bytes"]
    ):
        raise StorageLimitError("Storage quota or free-space reserve reached.")


def retention_inventory() -> list[dict[str, str | int]]:
    """Find authorized cleanup candidates without mutating the filesystem."""
    days = int(os.getenv("CROWDDNA_RETENTION_DAYS", "0"))
    if days <= 0:
        return []
    cutoff = time.time() - days * 86400
    candidates = []
    for kind, root in artifact_roots().items():
        metadata = "job.json" if kind == "job" else "session.json"
        for item in root.glob("*/" + metadata):
            try:
                identifier = artifact_id(kind, item.parent.name)
                modified = item.stat().st_mtime
            except (ValueError, OSError):
                continue
            if item.resolve() == item and modified <= cutoff:
                candidates.append({"kind": kind, "id": identifier, "modified_at": int(modified)})
    return sorted(candidates, key=lambda item: item["modified_at"])
