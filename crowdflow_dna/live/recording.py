"""Bounded recording of analyzed observations and experimental events."""

from __future__ import annotations

import csv
import json
import subprocess
import threading
import time
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any

_LIMIT_BYTES = 128 * 2**20
_CSV_COLUMNS = (
    "observation", "timestamp_s", "captured_at", "source_frame_index",
    "source_timestamp_s", "epoch", "estimated_count", "active_tracks", "density_map_count",
    "density_mode", "latency_ms", "fresh",
)


class Recorder:
    """Write selected JPEG frames and measurements behind a bounded queue."""

    def __init__(self, root: Path, seconds: int) -> None:
        self.root = root
        self.seconds = seconds
        self.dropped = 0
        self.error: str | None = None
        self._pending: Queue[tuple[dict[str, Any], bytes]] = Queue(maxsize=4)
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._worker = threading.Thread(target=self._write, name="live-recorder", daemon=True)
        self._worker.start()

    def add(self, row: dict[str, Any], jpeg: bytes) -> None:
        """Offer a result without delaying inference when disk writes fall behind."""
        if not self._finished.is_set():
            try:
                self._pending.put_nowait((row, jpeg))
            except Full:
                self.dropped += 1

    def _write(self) -> None:
        used = 0
        started = time.monotonic()
        try:
            self.root.mkdir(parents=True, exist_ok=False)
            with (
                (self.root / "observations.jsonl").open("w", encoding="utf-8") as observations,
                (self.root / "measurements.csv").open("w", encoding="utf-8", newline="") as table,
                (self.root / "tracks.txt").open("w", encoding="utf-8") as mot,
            ):
                writer = csv.DictWriter(table, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                while not self._stop.is_set() or not self._pending.empty():
                    if time.monotonic() - started >= self.seconds:
                        self.error = "Recording duration limit reached."
                        break
                    try:
                        row, jpeg = self._pending.get(timeout=0.1)
                    except Empty:
                        continue
                    payload = json.dumps(row, ensure_ascii=False)
                    used += len(payload.encode("utf-8")) + len(jpeg)
                    if used >= _LIMIT_BYTES:
                        self.error = "Recording size limit reached."
                        break
                    (self.root / f"{row['observation']:08d}.jpg").write_bytes(jpeg)
                    observations.write(payload + "\n")
                    writer.writerow(row)
                    for box in row["tracks"]:
                        # JPEG observation ordinals preserve gaps in the CSV/JSON sidecar.
                        unique_id = row["epoch"] * 1_000_000_000 + box["track_id"]
                        mot.write(
                            f"{row['observation']},{unique_id},{box['x']:.2f},{box['y']:.2f},"
                            f"{box['w']:.2f},{box['h']:.2f},{box['conf']:.4f},-1,-1,-1\n"
                        )
        except OSError:
            self.error = "Recording storage error."
        finally:
            self._finished.set()

    def stop(self) -> None:
        """Drain bounded pending writes."""
        self._stop.set()
        self._worker.join(timeout=5)

    @staticmethod
    def video(root: Path) -> Path:
        """Build a bounded MP4 at recorded observation intervals on demand."""
        output = root / "recording.mp4"
        if output.is_file():
            return output
        rows: list[tuple[int, float]] = []
        with (root / "observations.jsonl").open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except ValueError:
                    continue
                if isinstance(row, dict) and "observation" in row and "timestamp_s" in row:
                    rows.append((int(row["observation"]), float(row["timestamp_s"])))
        if not rows:
            raise ValueError("No recorded frames are available.")
        concat = root / "recording.concat"
        lines = ["ffconcat version 1.0"]
        for index, (ordinal, timestamp) in enumerate(rows):
            lines.extend((f"file {ordinal:08d}.jpg", "option framerate 1000"))
            if index + 1 < len(rows):
                duration = rows[index + 1][1] - timestamp
                lines.append(f"duration {max(0.001, duration):.6f}")
        concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary = root / "recording.tmp.mp4"
        try:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-y", "-protocol_whitelist", "file",
                 "-f", "concat", "-safe", "0",
                 "-i", str(concat), "-fps_mode", "vfr", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                 "-enc_time_base", "1:1000", "-video_track_timescale", "1000",
                 "-fs", str(_LIMIT_BYTES), str(temporary)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120,
            )
            verification = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
                 "-of", "csv=p=0", str(temporary)],
                capture_output=True, text=True, check=True, timeout=10,
            )
            if int(verification.stdout.strip()) != len(rows):
                raise ValueError("Recorded video frame count mismatch.")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
            concat.unlink(missing_ok=True)
        return output
