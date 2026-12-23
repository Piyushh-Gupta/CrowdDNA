"""M9.10 Unit tests for VenueStore schema, immutable revisions, historical assignments, media security, and safe deletion."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image, PngImagePlugin

from crowdflow_dna.api.security import SecurityStore
from crowdflow_dna.live.camera_registry import CameraCreate
from crowdflow_dna.venues.media import FloorplanMediaError, MAX_FLOORPLAN_BYTES
from crowdflow_dna.venues.schemas import (
    FOV_DISCLAIMER,
    CameraAssignmentCreate,
    FloorCreate,
    FloorplanAnnotationsUpdate,
    FloorplanCameraMarker,
    FloorplanFovCone,
    FloorplanZone,
    FloorUpdate,
    OperationalEventCreate,
    OperationalEventTransition,
    VenueCreate,
    VenueUpdate,
)
from crowdflow_dna.venues.store import VenueConflictError, VenueNotFoundError


def _png_bytes(width: int = 128, height: int = 96, *, extra_text: str | None = None, trailing: bytes = b"") -> bytes:
    img = Image.new("RGB", (width, height), color=(24, 90, 140))
    buf = io.BytesIO()
    if extra_text is not None:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Comment", extra_text)
        img.save(buf, format="PNG", pnginfo=meta)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue() + trailing


def _jpeg_with_exif(width: int = 128, height: int = 96) -> bytes:
    img = Image.new("RGB", (width, height), color=(180, 60, 40))
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMake"
    exif[0x010E] = "SensitiveLocationGPS"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue() + b"<!--trailing-polyglot-->"


def _webp_bytes(width: int = 128, height: int = 96) -> bytes:
    img = Image.new("RGBA", (width, height), color=(10, 200, 120, 255))
    buf = io.BytesIO()
    img.save(buf, format="WEBP")
    return buf.getvalue()


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SecurityStore:
    db_path = tmp_path / "security" / "state.sqlite3"
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(db_path))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    sec = SecurityStore(db_path)
    sec.create_user("admin-u", "admin", "OperatorPass#123!", bootstrap=True)
    sec.create_user("op-a", "operator", "OperatorPass#123!", actor="admin-u")
    sec.create_user("op-b", "operator", "OperatorPass#123!", actor="admin-u")
    sec.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-u")
    return sec


def test_schema_tables_and_registry_version(store: SecurityStore) -> None:
    """SecurityStore initializes all M9.10 tables and sets venue_registry schema version to 1."""
    assert store.venues.schema_version() == 1
    with sqlite3.connect(store.path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {
            "venues",
            "floors",
            "floorplan_images",
            "floorplan_revisions",
            "operational_events",
            "venue_camera_assignments",
            "operational_event_sessions",
        }.issubset(tables)
        ver = conn.execute(
            "SELECT schema_version FROM registry_schema_versions WHERE component='venue_registry'"
        ).fetchone()
        assert ver == (1,)


def test_immutable_floorplan_revisions_and_conflict_guard(store: SecurityStore) -> None:
    """Every image upload and annotation save creates an immutable revision with expected_revision_id guard."""
    admin = store.login("admin-u", "OperatorPass#123!")
    assert admin is not None
    admin_id = admin[1]

    venue = store.venues.create_venue(VenueCreate(name="Central Terminal", owner_username="op-a"), admin_id)
    floor = store.venues.create_floor(venue["id"], FloorCreate(name="Concourse A", level_order=1), admin_id)

    rev1 = store.venues.upload_floorplan(
        venue["id"],
        floor["id"],
        _png_bytes(200, 120, extra_text="EXIF_LEAK", trailing=b"<script>alert(1)</script>"),
        admin_id,
        content_type="image/png",
        original_filename="../evil/concourse.png",
        note="Initial blueprint",
    )
    assert rev1["revision_number"] == 1
    assert rev1["change_kind"] == "image_upload"
    assert rev1["parent_revision_id"] is None
    assert rev1["image"]["width_px"] == 200
    assert rev1["image"]["height_px"] == 120
    assert rev1["image"]["original_filename"] == "concourse.png"

    # Verify stored file is re-encoded without metadata or trailing bytes
    img_path, media_type = store.venues.resolve_floorplan_image(admin_id, venue["id"], floor["id"])
    assert media_type == "image/png"
    stored_bytes = img_path.read_bytes()
    assert b"EXIF_LEAK" not in stored_bytes
    assert b"<script>" not in stored_bytes

    # Stale expected_revision_id fails with VenueConflictError
    zone_id = uuid4()
    cam_id = uuid4()
    with pytest.raises(VenueConflictError):
        store.venues.save_floorplan_annotations(
            venue["id"],
            floor["id"],
            FloorplanAnnotationsUpdate(
                expected_revision_id=str(uuid4()),
                zones=[
                    FloorplanZone(
                        id=zone_id,
                        name="North Queue",
                        kind="queue",
                        points=[(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)],
                        capacity=120,
                    )
                ],
            ),
            admin_id,
        )

    rev2 = store.venues.save_floorplan_annotations(
        venue["id"],
        floor["id"],
        FloorplanAnnotationsUpdate(
            expected_revision_id=rev1["id"],
            zones=[
                FloorplanZone(
                    id=zone_id,
                    name="North Queue",
                    kind="queue",
                    points=[(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)],
                    capacity=120,
                )
            ],
            camera_markers=[
                FloorplanCameraMarker(
                    camera_id=cam_id,
                    x=0.25,
                    y=0.25,
                    label="Gate 1",
                    fov=FloorplanFovCone(heading_deg=90.0, spread_deg=60.0, radius_norm=0.2),
                )
            ],
            note="Added queue zone",
        ),
        admin_id,
    )
    assert rev2["revision_number"] == 2
    assert rev2["parent_revision_id"] == rev1["id"]
    assert rev2["image_id"] == rev1["image_id"]
    assert rev2["annotations"]["fov_disclaimer"] == FOV_DISCLAIMER
    assert rev2["annotations"]["camera_markers"][0]["fov"]["disclaimer"] == FOV_DISCLAIMER

    # Uploading a new image advances revision_number=3 and preserves annotations
    rev3 = store.venues.upload_floorplan(
        venue["id"],
        floor["id"],
        _jpeg_with_exif(160, 120),
        admin_id,
        content_type="image/jpeg",
        expected_revision_id=rev2["id"],
    )
    assert rev3["revision_number"] == 3
    assert rev3["parent_revision_id"] == rev2["id"]
    assert len(rev3["annotations"]["zones"]) == 1

    # Confirm rev1 and rev2 are completely immutable in history
    fetched_rev1 = store.venues.get_floorplan_revision(admin_id, venue["id"], floor["id"], rev1["id"])
    assert fetched_rev1["annotations"]["zones"] == []
    assert fetched_rev1["revision_number"] == 1


def test_historical_camera_assignments_and_deleted_camera_hydration(store: SecurityStore) -> None:
    """Unassigning preserves history (active=0) and deleting a camera hydrates camera_deleted=True."""
    admin_id = store.login("admin-u", "OperatorPass#123!")[1]
    cam = store.cameras.create_camera(
        CameraCreate(display_name="Gate Cam A", source_id="gate_a.mp4", owner_username="op-a"),
        admin_id,
        source_kind="replay",
    )
    venue = store.venues.create_venue(VenueCreate(name="Arena", owner_username="op-a"), admin_id)
    f1 = store.venues.create_floor(venue["id"], FloorCreate(name="Level 1", level_order=1), admin_id)
    f2 = store.venues.create_floor(venue["id"], FloorCreate(name="Level 2", level_order=2), admin_id)

    a1 = store.venues.assign_camera(
        venue["id"], f1["id"], CameraAssignmentCreate(camera_id=cam["id"], label="Entry"), admin_id
    )
    assert a1["active"] is True
    assert a1["camera_deleted"] is False

    # Cannot assign same camera twice simultaneously
    with pytest.raises(VenueConflictError):
        store.venues.assign_camera(
            venue["id"], f2["id"], CameraAssignmentCreate(camera_id=cam["id"]), admin_id
        )

    unassigned = store.venues.unassign_camera(venue["id"], f1["id"], a1["id"], admin_id)
    assert unassigned["active"] is False
    assert unassigned["unassigned_by"] == "admin-u"
    assert unassigned["unassigned_at"] is not None

    # Can assign to floor 2 now, while floor 1 retains historical row
    a2 = store.venues.assign_camera(
        venue["id"], f2["id"], CameraAssignmentCreate(camera_id=cam["id"], label="Balcony"), admin_id
    )
    assert a2["active"] is True

    # Delete camera from registry
    assert store.cameras.delete_camera(cam["id"], admin_id, active_session=False) is True

    history = store.venues.list_assignments(admin_id, venue["id"], include_historical=True)
    assert len(history) == 2
    assert all(item["camera_deleted"] is True for item in history)
    assert all(item["camera_name"] == "Gate Cam A" for item in history)


def test_safe_deletion_conflicts_and_post_commit_media_cleanup(store: SecurityStore) -> None:
    """Deletion blocks on active events or bound active sessions without deleting floorplan files."""
    admin_id = store.login("admin-u", "OperatorPass#123!")[1]
    op_a = store.login("op-a", "OperatorPass#123!")[1]

    venue = store.venues.create_venue(VenueCreate(name="Expo Hall", owner_username="op-a"), admin_id)
    floor = store.venues.create_floor(venue["id"], FloorCreate(name="Main Hall"), admin_id)
    store.venues.upload_floorplan(venue["id"], floor["id"], _webp_bytes(), admin_id, content_type="image/webp")
    img_path, _ = store.venues.resolve_floorplan_image(admin_id, venue["id"], floor["id"])
    assert img_path.is_file()

    # Optimistic version conflicts
    with pytest.raises(VenueConflictError):
        store.venues.update_venue(venue["id"], VenueUpdate(expected_version=99, name="X"), admin_id)
    with pytest.raises(VenueConflictError):
        store.venues.update_floor(venue["id"], floor["id"], FloorUpdate(expected_version=99, name="X"), admin_id)

    event = store.venues.create_event(
        venue["id"], OperationalEventCreate(name="Morning Rush", floor_id=floor["id"]), admin_id
    )
    store.venues.transition_event(op_a, venue["id"], event["id"], OperationalEventTransition(status="active"))

    sid = str(uuid4())
    store.venues.bind_event_session(op_a, venue["id"], event["id"], session_id=sid)

    # Blocked by active event
    with pytest.raises(VenueConflictError):
        store.venues.delete_floor(venue["id"], floor["id"], admin_id)
    with pytest.raises(VenueConflictError):
        store.venues.delete_venue(venue["id"], admin_id)
    with pytest.raises(VenueConflictError):
        store.venues.delete_event(venue["id"], event["id"], admin_id)
    assert img_path.is_file()

    # Complete event, but session is still streaming -> still blocked!
    store.venues.transition_event(op_a, venue["id"], event["id"], OperationalEventTransition(status="completed"))
    for state in ("connecting", "streaming", "reconnecting", "paused", "stopping"):
        with pytest.raises(VenueConflictError):
            store.venues.delete_event(venue["id"], event["id"], admin_id, session_states={sid: state})
        with pytest.raises(VenueConflictError):
            store.venues.delete_floor(venue["id"], floor["id"], admin_id, session_states={sid: state})
        with pytest.raises(VenueConflictError):
            store.venues.delete_venue(venue["id"], admin_id, session_states={sid: state})
    assert img_path.is_file()

    # Once session stops, deletion succeeds and unreferenced image file is removed post-commit
    assert store.venues.delete_floor(venue["id"], floor["id"], admin_id, session_states={sid: "stopped"}) is True
    assert not img_path.exists()
    with pytest.raises(VenueNotFoundError):
        store.venues.get_floor(admin_id, venue["id"], floor["id"])


def test_media_validation_rejects_svg_polyglot_oversize_and_bad_dimensions(store: SecurityStore) -> None:
    """FloorplanMediaStorage rejects SVG, HTML polyglots, >10 MiB payloads, and out-of-bound dimensions."""
    media = store.venues.media

    with pytest.raises(FloorplanMediaError) as svg_exc:
        media.save(b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>', content_type="image/svg+xml")
    assert svg_exc.value.status_code == 415

    with pytest.raises(FloorplanMediaError) as html_exc:
        media.save(b"<!DOCTYPE html><html><body>xss</body></html>", content_type="text/html")
    assert html_exc.value.status_code == 415

    # PNG content-type with HTML bytes -> magic check rejects 415
    with pytest.raises(FloorplanMediaError) as fake_exc:
        media.save(b"<html><body>not png</body></html>", content_type="image/png")
    assert fake_exc.value.status_code == 415

    # > 10 MiB -> 413
    with pytest.raises(FloorplanMediaError) as size_exc:
        media.save(b"\x89PNG\r\n\x1a\n" + b"\x00" * MAX_FLOORPLAN_BYTES, content_type="image/png")
    assert size_exc.value.status_code == 413

    # Dimensions < 64 -> 422
    with pytest.raises(FloorplanMediaError) as tiny_exc:
        media.save(_png_bytes(32, 64), content_type="image/png")
    assert tiny_exc.value.status_code == 422

    # Dimensions > 25_000_000 pixels (e.g. 6000x5000 = 30M) -> 422
    with pytest.raises(FloorplanMediaError) as bomb_exc:
        media.save(_png_bytes(6000, 5000), content_type="image/png")
    assert bomb_exc.value.status_code == 422

    # EXIF and trailing polyglot stripped from JPEG
    saved = media.save(_jpeg_with_exif(128, 96), content_type="image/jpeg")
    stored = media.resolve_path(saved.storage_filename).read_bytes()
    assert b"SecretCameraMake" not in stored
    assert b"trailing-polyglot" not in stored

    # Path traversal rejected
    with pytest.raises(FloorplanMediaError) as trav_exc:
        media.resolve_path("../../etc/passwd")
    assert trav_exc.value.status_code == 404
