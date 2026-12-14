"""Resolve public source identifiers to locally approved FFmpeg inputs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from crowdflow_dna.live.network import validate_endpoint

@dataclass(frozen=True)
class Source:
    """A server-enrolled source. The private locator never enters API payloads."""

    id: str
    kind: str
    locator: str = field(repr=False)
    width: int = 960
    height: int = 540
    fps: float = 25.0

    def public(self) -> dict[str, str]:
        """Return safe, selectable source metadata."""
        return {"id": self.id, "kind": self.kind}

    def input_args(self, relay: str | None = None) -> list[str]:
        """Build input options without shell expansion."""
        if self.kind == "replay":
            return ["-re", "-protocol_whitelist", "file,pipe", "-f",
                    "avi" if Path(self.locator).suffix.lower() == ".avi" else "mov", "-i", self.locator]
        if self.kind == "webcam":
            if sys.platform == "win32":
                return ["-f", "dshow", "-framerate", str(self.fps), "-i", f"video={self.locator}"]
            return ["-f", "v4l2", "-framerate", str(self.fps), "-i", self.locator]
        if relay is None:
            raise ValueError("Network input requires a pinned relay.")
        if self.kind == "rtsp":
            return [
                "-fflags", "nobuffer", "-flags", "low_delay",
                "-analyzeduration", "250000", "-probesize", "262144",
                "-protocol_whitelist", "tcp,rtp,rtsp", "-rtsp_transport", "tcp", "-i", relay,
            ]
        return ["-protocol_whitelist", "http,tcp", "-format_whitelist",
                "mpegts,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,avi,flv", "-i", relay]


def available_sources() -> dict[str, Source]:
    """List replay samples and operator-enrolled cameras and network inputs."""
    root = Path(os.environ.get("CROWDDNA_LIVE_REPLAY_ROOT", "data/raw")).resolve()
    sources: dict[str, Source] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".mp4", ".avi"} or not path.is_file():
            continue
        real = path.resolve()
        if real.is_relative_to(root):
            alias = path.relative_to(root).as_posix()
            sources[alias] = Source(alias, "replay", str(real))

    try:
        configured = json.loads(os.environ.get("CROWDDNA_LIVE_SOURCES", "{}"))
        if not isinstance(configured, dict):
            raise ValueError
        for alias, item in configured.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", alias):
                raise ValueError
            kind = item["kind"]
            locator = item["input"]
            if not isinstance(locator, str) or not locator or any(ord(c) < 32 for c in locator):
                raise ValueError
            if kind in {"rtsp", "http"}:
                parsed = urlsplit(locator)
                if not parsed.hostname or parsed.scheme not in (
                    {"rtsp"} if kind == "rtsp" else {"http", "https"}
                ):
                    raise ValueError
                validate_endpoint(locator)
            elif kind == "webcam":
                if sys.platform != "win32" and not re.fullmatch(r"/dev/video\d+", locator):
                    raise ValueError
            else:
                raise ValueError
            width, height, fps = int(item.get("width", 960)), int(item.get("height", 540)), float(item.get("fps", 25))
            if not (2 <= width <= 3840 and 2 <= height <= 2160 and 1 <= fps <= 60):
                raise ValueError
            sources[alias] = Source(alias, kind, locator, width, height, fps)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise ValueError("Invalid operator live-source configuration.") from None
    return sources
