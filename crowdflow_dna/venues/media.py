"""Hardened floorplan image validation, EXIF/metadata stripping, and path-jailed storage."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_FLOORPLAN_BYTES = 10 * 1024 * 1024
MIN_DIMENSION_PX = 64
MAX_DIMENSION_PX = 8192
MAX_IMAGE_PIXELS = 25_000_000

_FORMAT_TO_MEDIA = {
    "PNG": ("image/png", ".png"),
    "JPEG": ("image/jpeg", ".jpg"),
    "WEBP": ("image/webp", ".webp"),
}
_ALLOWED_CONTENT_TYPES = {
    "",
    "application/octet-stream",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
}
_SAFE_STORAGE_NAME = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(png|jpg|webp)$")
_logger = logging.getLogger(__name__)


class FloorplanMediaError(ValueError):
    """Raised when a floorplan upload fails security or structural validation."""

    def __init__(self, detail: str, *, status_code: int = 422) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedFloorplanImage:
    """Sanitized, re-encoded floorplan image written safely under the floorplan root."""

    image_id: str
    storage_filename: str
    media_type: str
    width_px: int
    height_px: int
    byte_size: int
    sha256: str
    original_filename: str


def _detect_magic_format(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _sanitize_original_filename(filename: str | None) -> str:
    if not filename:
        return ""
    base = Path(filename.replace("\\", "/")).name
    cleaned = "".join(ch for ch in base if 32 <= ord(ch) < 127)
    return cleaned.strip()[:120]


def _check_dimensions(width: int, height: int) -> None:
    if (
        width < MIN_DIMENSION_PX
        or height < MIN_DIMENSION_PX
        or width > MAX_DIMENSION_PX
        or height > MAX_DIMENSION_PX
    ):
        raise FloorplanMediaError(
            f"Floorplan dimensions must be between {MIN_DIMENSION_PX} and {MAX_DIMENSION_PX} pixels per side.",
            status_code=422,
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise FloorplanMediaError(
            f"Floorplan resolution exceeds the {MAX_IMAGE_PIXELS:,} pixel limit.",
            status_code=422,
        )


def _reencode_clean_image(img: Image.Image, target_format: str) -> tuple[bytes, int, int]:
    """Decode, strip EXIF/XMP/ICC/trailing bytes, and re-encode deterministically."""
    try:
        img.load()
        transposed = ImageOps.exif_transpose(img)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise FloorplanMediaError("Floorplan image triggers decompression limits.", status_code=422) from None
    except (OSError, SyntaxError, ValueError, UnidentifiedImageError):
        raise FloorplanMediaError("Floorplan image data is corrupt or invalid.", status_code=422) from None

    width, height = transposed.size
    _check_dimensions(width, height)

    has_alpha = transposed.mode in {"RGBA", "LA", "PA"} or "transparency" in transposed.info
    out = io.BytesIO()
    if target_format == "PNG":
        clean = transposed.convert("RGBA" if has_alpha else "RGB")
        clean.save(out, format="PNG")
    elif target_format == "JPEG":
        clean = transposed.convert("RGB")
        clean.save(out, format="JPEG", quality=92)
    elif target_format == "WEBP":
        clean = transposed.convert("RGBA" if has_alpha else "RGB")
        clean.save(out, format="WEBP", quality=90)
    else:
        raise FloorplanMediaError("Unsupported floorplan image format.", status_code=415)

    clean_bytes = out.getvalue()
    if len(clean_bytes) > MAX_FLOORPLAN_BYTES:
        raise FloorplanMediaError("Re-encoded floorplan exceeds the 10 MiB size limit.", status_code=413)
    return clean_bytes, width, height


def validate_and_reencode_floorplan(
    raw_bytes: bytes,
    *,
    content_type: str | None = None,
) -> tuple[bytes, str, str, int, int]:
    """Validate PNG/JPEG/WebP magic bytes + Pillow decode, enforce bounds, and strip metadata.

    Args:
        raw_bytes: Untrusted uploaded image bytes.
        content_type: Optional declared MIME content type from multipart metadata.

    Returns:
        Tuple of ``(clean_bytes, media_type, extension, width_px, height_px)``.

    Raises:
        FloorplanMediaError: On size limit (413), unsupported format/polyglot (415), or corrupt/oversized pixels (422).
    """
    if len(raw_bytes) > MAX_FLOORPLAN_BYTES:
        raise FloorplanMediaError("Floorplan file exceeds the 10 MiB limit.", status_code=413)
    if not raw_bytes:
        raise FloorplanMediaError("Floorplan file is empty.", status_code=422)

    declared_mime = (content_type or "").split(";", 1)[0].strip().lower()
    if declared_mime not in _ALLOWED_CONTENT_TYPES:
        raise FloorplanMediaError(
            "Unsupported floorplan media type; upload PNG, JPEG, or WebP.",
            status_code=415,
        )

    magic_format = _detect_magic_format(raw_bytes)
    if magic_format is None:
        raise FloorplanMediaError(
            "Unsupported or invalid image signature; only PNG, JPEG, and WebP are accepted.",
            status_code=415,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(raw_bytes), formats=["PNG", "JPEG", "WEBP"]) as probe:
                if probe.format != magic_format:
                    raise FloorplanMediaError(
                        "Image header does not match its detected format.",
                        status_code=415,
                    )
                _check_dimensions(*probe.size)
                probe.verify()
        except FloorplanMediaError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise FloorplanMediaError("Floorplan image triggers decompression limits.", status_code=422) from None
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            raise FloorplanMediaError("Floorplan image failed structural verification.", status_code=422) from None

        try:
            with Image.open(io.BytesIO(raw_bytes), formats=["PNG", "JPEG", "WEBP"]) as decoded:
                if decoded.format != magic_format:
                    raise FloorplanMediaError("Image format mismatch.", status_code=415)
                clean_bytes, width, height = _reencode_clean_image(decoded, magic_format)
        except FloorplanMediaError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise FloorplanMediaError("Floorplan image triggers decompression limits.", status_code=422) from None
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            raise FloorplanMediaError("Floorplan image failed decoding.", status_code=422) from None

    media_type, ext = _FORMAT_TO_MEDIA[magic_format]
    return clean_bytes, media_type, ext, width, height


class FloorplanMediaStorage:
    """UUID-addressed, path-jailed storage for sanitized floorplan images."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def save(
        self,
        raw_bytes: bytes,
        *,
        content_type: str | None = None,
        original_filename: str | None = None,
    ) -> ValidatedFloorplanImage:
        """Validate, re-encode, and atomically persist a floorplan image under a UUID filename."""
        clean_bytes, media_type, ext, width, height = validate_and_reencode_floorplan(
            raw_bytes,
            content_type=content_type,
        )
        image_id = str(uuid4())
        storage_filename = f"{image_id}{ext}"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        dest = self.resolve_path(storage_filename, must_exist=False)
        tmp_path = self.root / f".tmp-{image_id}"
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(clean_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest)
        except OSError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise FloorplanMediaError(f"Failed to persist floorplan image: {exc}", status_code=500) from exc

        digest = hashlib.sha256(clean_bytes).hexdigest()
        return ValidatedFloorplanImage(
            image_id=image_id,
            storage_filename=storage_filename,
            media_type=media_type,
            width_px=width,
            height_px=height,
            byte_size=len(clean_bytes),
            sha256=digest,
            original_filename=_sanitize_original_filename(original_filename),
        )

    def resolve_path(self, storage_filename: str, *, must_exist: bool = True) -> Path:
        """Resolve a stored UUID filename strictly inside the configured floorplan root."""
        if not _SAFE_STORAGE_NAME.fullmatch(storage_filename):
            raise FloorplanMediaError("Invalid floorplan storage identifier.", status_code=404)
        candidate = (self.root / storage_filename).resolve()
        if not candidate.is_relative_to(self.root) or candidate.parent != self.root:
            raise FloorplanMediaError("Floorplan path escapes storage root.", status_code=404)
        if candidate.is_symlink():
            raise FloorplanMediaError("Floorplan symlink access is forbidden.", status_code=404)
        if must_exist and not candidate.is_file():
            raise FloorplanMediaError("Floorplan image file is unavailable.", status_code=404)
        return candidate

    def delete_files(self, filenames: Sequence[str]) -> None:
        """Best-effort post-commit removal of unreferenced floorplan image files."""
        for name in filenames:
            try:
                path = self.resolve_path(name, must_exist=False)
                if path.is_file():
                    path.unlink(missing_ok=True)
            except (FloorplanMediaError, OSError) as exc:
                _logger.warning("floorplan_cleanup_skipped file=%s reason=%s", name, type(exc).__name__)
