"""Local M9 account bootstrap and security-state backup commands."""

from __future__ import annotations

import argparse
from contextlib import closing
from getpass import getpass
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3

from crowdflow_dna.api.security import security_store
from crowdflow_dna.api.storage import artifact_id, artifact_roots


def _check_db(path: Path) -> None:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed.")
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"users", "sessions", "ownership", "audit"}.issubset(tables):
            raise ValueError("Backup does not contain a security database.")


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


_JOB_FILES = {"job.json", "annotated.mp4", "source.mp4", "source.avi", "predictions_mot.txt"}
_LIVE_FILES = {"session.json", "observations.jsonl", "measurements.csv", "tracks.txt", "recording.mp4"}


def _valid_artifact(kind: str, identifier: str, filename: str) -> bool:
    if kind not in {"job", "live"}:
        return False
    try:
        if artifact_id(kind, identifier) != identifier:
            return False
    except ValueError:
        return False
    return (filename in _JOB_FILES if kind == "job" else
            filename in _LIVE_FILES or re.fullmatch(r"[0-9]+\.jpg", filename) is not None)


def _verified_backup(directory: Path) -> tuple[Path, list[tuple[str, str, str]]]:
    source = directory / "state.sqlite3"
    checksum = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if checksum.get("schema") != 1 or checksum.get("sha256") != _hash(source):
        raise ValueError("Backup checksum does not match.")
    _check_db(source)
    inventory = []
    root = directory.resolve()
    for relative, digest in checksum.get("media", {}).items():
        parts = relative.split("/")
        if len(parts) != 3 or not _valid_artifact(*parts):
            raise ValueError("Backup media inventory contains an invalid entry.")
        file = root.joinpath("media", *parts)
        if file.resolve() != file or _hash(file) != digest:
            raise ValueError("Backup media checksum does not match.")
        inventory.append(tuple(parts))
    return source, inventory


def backup(directory: Path, include_media: bool = False) -> None:
    """Snapshot SQLite and emit a SHA-256 integrity manifest."""
    source = security_store().path
    _check_db(source)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    destination = directory / "state.sqlite3"
    with (
        closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original,
        closing(sqlite3.connect(destination)) as copy,
    ):
        original.backup(copy)
    _check_db(destination)
    manifest = {"schema": 1, "sha256": _hash(destination)}
    if include_media:
        media = {}
        for kind, root in artifact_roots().items():
            for source_file in sorted(root.glob("*/*")):
                identifier, filename = source_file.parent.name, source_file.name
                if not _valid_artifact(kind, identifier, filename) or not source_file.is_file():
                    continue
                if source_file.resolve() != source_file:
                    raise ValueError("Refusing to back up media through a linked path.")
                child = directory / "media" / kind / identifier / filename
                child.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_file, child)
                media[f"{kind}/{identifier}/{filename}"] = _hash(child)
        manifest["media"] = media
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def restore(directory: Path, destination: Path, media_destination: Path | None = None) -> None:
    """Verify and restore into a new file, revoking all copied sessions."""
    source, inventory = _verified_backup(directory)
    if destination.exists():
        raise ValueError("The destination database already exists.")
    if inventory and media_destination is None:
        raise ValueError("A new media destination is required for this backup.")
    if media_destination is not None:
        media_destination.mkdir(mode=0o700, parents=True, exist_ok=False)
        for kind, identifier, filename in inventory:
            name = "jobs" if kind == "job" else "live"
            restored = media_destination / name / identifier / filename
            restored.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / "media" / kind / identifier / filename, restored)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with destination.open("xb"):
        pass
    try:
        with (
            closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original,
            closing(sqlite3.connect(destination)) as copy,
        ):
            original.backup(copy)
            with copy:
                copy.execute("DELETE FROM sessions")
        _check_db(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def main() -> None:
    """Run strictly local operator administration."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    bootstrap = sub.add_parser("bootstrap")
    bootstrap.add_argument("username")
    for command in ("backup", "verify", "restore"):
        action = sub.add_parser(command)
        action.add_argument("directory", type=Path)
        if command == "restore":
            action.add_argument("destination", type=Path)
            action.add_argument("--media-destination", type=Path)
        elif command == "backup":
            action.add_argument("--include-media", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "bootstrap":
            first = getpass("Administrator password: ")
            if first != getpass("Confirm password: "):
                raise ValueError("Passwords did not match.")
            security_store().create_user(args.username, "admin", first, bootstrap=True)
        elif args.command == "backup":
            backup(args.directory, args.include_media)
        elif args.command == "verify":
            _verified_backup(args.directory)
        elif args.command == "restore":
            restore(args.directory, args.destination, args.media_destination)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Operation failed: {type(exc).__name__}\n")
    print("Operation completed.")


if __name__ == "__main__":
    main()
