"""Cross-cutting M9.10 security, upload safety, historical provenance, and scientific rigor tests."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

# Import security before crowdflow_dna.venues.* to avoid the circular import
# between venues.schemas -> api.operational_models -> api.__init__ -> security -> venues.store.
import crowdflow_dna.api.security  # noqa: F401
from crowdflow_dna.venues.media import MAX_FLOORPLAN_BYTES, FloorplanMediaError, FloorplanMediaStorage
from crowdflow_dna.venues.schemas import FOV_DISCLAIMER, VENUE_MONITORING_NOTICE

_UUID_IMAGE_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(png|jpg|webp)$"
)
_FORBIDDEN_SCIENTIFIC_KEYS = {
    "total_occupancy",
    "sum_people_count",
    "global_occupancy",
    "aggregate_count",
    "combined_density",
    "spatial_distance",
    "physical_overlap",
    "camera_overlap",
    "distance_m",
}


def _write_clip(path: Path, *, frames: int = 12, width: int = 96, height: int = 72, fps: float = 12.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            x = 10 + (idx * 2) % 48
            cv2.rectangle(img, (x, 10), (x + 18, 52), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _make_png_with_exif_and_trailer(width: int = 256, height: int = 192) -> bytes:
    img = Image.new("RGB", (width, height), color=(28, 92, 148))
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "SecretInternalMapper")
    info.add_text("Author", "ClassifiedOperator")
    info.add_text("Comment", "GPS:37.7749,-122.4194")
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue() + b"<!--trailing-png-polyglot-->"


def _make_jpeg_with_exif_and_trailer(width: int = 256, height: int = 192) -> bytes:
    img = Image.new("RGB", (width, height), color=(170, 70, 45))
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraVendor"
    exif[0x010E] = "PrivateVenueBlueprint"
    exif[0x0131] = "InternalCADv9"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue() + b"<script>alert('polyglot')</script>"


def _make_png_dims(width: int, height: int) -> bytes:
    img = Image.new("L", (width, height), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _login(client: TestClient, username: str, password: str = "OperatorPass#123!") -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


def _collect_all_keys(node: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(node, list):
        for item in node:
            keys.update(_collect_all_keys(item))
    return keys


@pytest.fixture()
def sec_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Path]]:
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_north.mp4")
    _write_clip(replay_root / "gate_south.mp4")

    db_path = tmp_path / "security" / "state.sqlite3"
    floorplan_dir = tmp_path / "floorplans"
    live_root = tmp_path / "live_recordings"
    jobs_root = tmp_path / "jobs"

    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(db_path))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(floorplan_dir))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(live_root))
    monkeypatch.setenv("CROWDDNA_JOBS_ROOT", str(jobs_root))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    monkeypatch.setenv(
        "CROWDDNA_LIVE_SOURCES",
        json.dumps(
            {
                "rtsp_secret_cam": {
                    "kind": "rtsp",
                    "input": "rtsp://svc_user:SuperSecret99@127.0.0.1:8554/gate",
                    "width": 640,
                    "height": 480,
                    "fps": 15,
                }
            }
        ),
    )
    monkeypatch.delenv("CROWDDNA_MAX_LIVE_SESSIONS", raising=False)

    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.live.admission as adm_mod
    import crowdflow_dna.live.session as sess_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-sec", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("op-owner", "operator", "OperatorPass#123!", actor="admin-sec")
    store.create_user("op-other", "operator", "OperatorPass#123!", actor="admin-sec")
    store.create_user("viewer-owner", "viewer", "OperatorPass#123!", actor="admin-sec")
    store.create_user("viewer-other", "viewer", "OperatorPass#123!", actor="admin-sec")

    monkeypatch.setattr(live_mod, "inference_admission", adm_mod.InferenceAdmission())
    monkeypatch.setattr(sess_mod, "inference_admission", live_mod.inference_admission)
    live_mod._sessions.clear()
    live_mod._active_ws_per_session.clear()
    live_mod._active_ws_total = 0

    try:
        yield {"tmp": tmp_path, "db": db_path, "floorplans": floorplan_dir}
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        sec_mod._store_at.cache_clear()


@pytest.fixture()
def api(sec_env: dict[str, Path]) -> Iterator[TestClient]:
    import crowdflow_dna.api.app as app_mod

    app = app_mod.create_app()
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def test_upload_security_rejects_svg_polyglot_oversize_and_pixel_bombs(
    api: TestClient,
    sec_env: dict[str, Path],
) -> None:
    """Reject SVG scripts, spoofed PNG HTML/polyglots, >10 MiB payloads, and oversized pixel bombs."""
    admin_csrf = _login(api, "admin-sec")
    venue_id = api.post("/api/venues", headers=admin_csrf, json={"name": "Upload Lab"}).json()["id"]
    floor_id = api.post(
        f"/api/venues/{venue_id}/floors", headers=admin_csrf, json={"name": "Ground"},
    ).json()["id"]
    upload_url = f"/api/venues/{venue_id}/floors/{floor_id}/floorplan"

    # 1. Explicit SVG with script -> 415
    svg_script = b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>"
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("plan.svg", svg_script, "image/svg+xml")},
    ).status_code == 415

    # 2. SVG spoofed with image/png MIME and .png extension -> 415
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("spoof.png", svg_script, "image/png")},
    ).status_code == 415

    # 3. HTML/script payload disguised as .png -> 415
    html_payload = b"<!DOCTYPE html><html><body><script>alert(1)</script></body></html>"
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("evil.png", html_payload, "image/png")},
    ).status_code == 415

    # 4. PNG magic header followed by HTML/script -> 422 (corrupt structural verification)
    magic_polyglot = b"\x89PNG\r\n\x1a\n<html><script>alert(1)</script></html>"
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("polyglot.png", magic_polyglot, "image/png")},
    ).status_code == 422

    # 5. > 10 MiB payload -> 413 (handler exact limit and AccessBoundary limit)
    handler_over = b"\x89PNG\r\n\x1a\n" + b"\x00" * MAX_FLOORPLAN_BYTES
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("handler_over.png", handler_over, "image/png")},
    ).status_code == 413

    boundary_over = b"\x89PNG\r\n\x1a\n" + b"\x00" * (MAX_FLOORPLAN_BYTES + 128_000)
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("boundary_over.png", boundary_over, "image/png")},
    ).status_code == 413

    # 6. Undersized, oversized side, pixel-budget overflow, and Pillow decompression bomb -> 422
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("tiny.png", _make_png_dims(63, 100), "image/png")},
    ).status_code == 422
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("wide.png", _make_png_dims(8193, 100), "image/png")},
    ).status_code == 422
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("budget.png", _make_png_dims(5001, 5000), "image/png")},
    ).status_code == 422
    assert api.post(
        upload_url,
        headers=admin_csrf,
        files={"file": ("bomb.png", _make_png_dims(10000, 10000), "image/png")},
    ).status_code == 422

    # Confirm nothing was written to floorplan directory on rejected uploads
    if sec_env["floorplans"].exists():
        assert list(sec_env["floorplans"].iterdir()) == []


def test_upload_exif_stripping_uuid_jail_and_security_headers(
    api: TestClient,
    sec_env: dict[str, Path],
) -> None:
    """Verify EXIF/metadata stripping on PNG and JPEG re-encode, UUID root jail, and image headers."""
    admin_csrf = _login(api, "admin-sec")
    venue_id = api.post("/api/venues", headers=admin_csrf, json={"name": "Media Jail"}).json()["id"]
    floor_id = api.post(
        f"/api/venues/{venue_id}/floors", headers=admin_csrf, json={"name": "L1"},
    ).json()["id"]

    png_res = api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=admin_csrf,
        files={"file": ("../../evil/map.png", _make_png_with_exif_and_trailer(), "image/png")},
        data={"note": "PNG v1"},
    )
    assert png_res.status_code == 201, png_res.text
    rev1 = png_res.json()
    assert rev1["image"]["original_filename"] == "map.png"

    jpg_res = api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=admin_csrf,
        files={"file": ("blueprint.jpg", _make_jpeg_with_exif_and_trailer(), "image/jpeg")},
        data={"note": "JPEG v2", "expected_revision_id": rev1["id"]},
    )
    assert jpg_res.status_code == 201, jpg_res.text
    rev2 = jpg_res.json()

    # Stored files are direct UUID children of floorplan_dir
    stored_files = list(sec_env["floorplans"].iterdir())
    assert len(stored_files) == 2
    for path in stored_files:
        assert path.is_file()
        assert path.parent == sec_env["floorplans"].resolve()
        assert _UUID_IMAGE_RE.fullmatch(path.name)

    # Path-traversal & symlink hardening on FloorplanMediaStorage
    storage = FloorplanMediaStorage(sec_env["floorplans"])
    with pytest.raises(FloorplanMediaError) as exc_traversal:
        storage.resolve_path("../escape.png")
    assert exc_traversal.value.status_code == 404
    with pytest.raises(FloorplanMediaError) as exc_nested:
        storage.resolve_path(f"sub/{uuid4()}.png")
    assert exc_nested.value.status_code == 404

    # Validate served PNG image headers & stripped metadata
    png_get = api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/image?revision_id={rev1['id']}")
    assert png_get.status_code == 200
    assert png_get.headers["x-content-type-options"] == "nosniff"
    assert png_get.headers["cache-control"] == "private, no-store"
    assert png_get.headers["content-type"] == "image/png"
    assert b"SecretInternalMapper" not in png_get.content
    assert b"ClassifiedOperator" not in png_get.content
    assert b"trailing-png-polyglot" not in png_get.content
    with Image.open(io.BytesIO(png_get.content)) as decoded_png:
        assert len(decoded_png.getexif()) == 0
        assert "Software" not in decoded_png.info
        assert "Author" not in decoded_png.info
        assert "Comment" not in decoded_png.info

    # Validate served JPEG image headers & stripped EXIF/polyglot
    jpg_get = api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/image?revision_id={rev2['id']}")
    assert jpg_get.status_code == 200
    assert jpg_get.headers["x-content-type-options"] == "nosniff"
    assert jpg_get.headers["cache-control"] == "private, no-store"
    assert jpg_get.headers["content-type"] == "image/jpeg"
    assert b"SecretCameraVendor" not in jpg_get.content
    assert b"PrivateVenueBlueprint" not in jpg_get.content
    assert b"InternalCADv9" not in jpg_get.content
    assert b"<script>" not in jpg_get.content
    with Image.open(io.BytesIO(jpg_get.content)) as decoded_jpg:
        assert len(decoded_jpg.getexif()) == 0


def test_csrf_rbac_cross_owner_isolation_and_audit_log(
    api: TestClient,
    sec_env: dict[str, Path],
) -> None:
    """Enforce CSRF checks, viewer/operator/admin RBAC, cross-owner 404 isolation, and audit logs."""
    admin_csrf = _login(api, "admin-sec")

    # Setup camera, venue, floor, floorplan, event owned by op-owner
    cam = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Sec Cam", "source_id": "gate_north.mp4", "owner_username": "op-owner"},
    ).json()
    venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Terminal West", "owner_username": "op-owner"},
    ).json()
    venue_id = venue["id"]
    floor = api.post(
        f"/api/venues/{venue_id}/floors",
        headers=admin_csrf,
        json={"name": "Concourse"},
    ).json()
    floor_id = floor["id"]
    rev = api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=admin_csrf,
        files={"file": ("plan.png", _make_png_dims(160, 120), "image/png")},
    ).json()
    event = api.post(
        f"/api/venues/{venue_id}/events",
        headers=admin_csrf,
        json={"name": "Peak Hour", "floor_id": floor_id},
    ).json()
    event_id = event["id"]

    # 1. CSRF enforcement: missing or invalid X-CrowdDNA-CSRF returns 403 on all mutations
    assert api.post("/api/venues", json={"name": "NoCSRF"}).status_code == 403
    assert api.patch(f"/api/venues/{venue_id}", json={"name": "NoCSRF"}).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}").status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers={"X-CrowdDNA-CSRF": "wrong-token"},
        files={"file": ("plan.png", _make_png_dims(160, 120), "image/png")},
    ).status_code == 403
    assert api.put(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/annotations",
        json={"expected_revision_id": rev["id"], "zones": []},
    ).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        json={"status": "active"},
    ).status_code == 403

    # 2. Viewer RBAC: 403 on EVERY POST/PATCH/PUT/DELETE mutation (and 404 on cross-owner GET)
    viewer_csrf = _login(api, "viewer-owner")
    assert api.get(f"/api/venues/{venue_id}").status_code == 404  # viewer-owner != op-owner
    assert api.post("/api/venues", headers=viewer_csrf, json={"name": "Denied"}).status_code == 403
    assert api.patch(f"/api/venues/{venue_id}", headers=viewer_csrf, json={"name": "Denied"}).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}", headers=viewer_csrf).status_code == 403
    assert api.post(f"/api/venues/{venue_id}/floors", headers=viewer_csrf, json={"name": "F"}).status_code == 403
    assert api.patch(
        f"/api/venues/{venue_id}/floors/{floor_id}", headers=viewer_csrf, json={"name": "F2"},
    ).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}/floors/{floor_id}", headers=viewer_csrf).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=viewer_csrf,
        files={"file": ("p.png", _make_png_dims(128, 128), "image/png")},
    ).status_code == 403
    assert api.put(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/annotations",
        headers=viewer_csrf,
        json={"expected_revision_id": rev["id"], "zones": []},
    ).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/cameras",
        headers=viewer_csrf,
        json={"camera_id": cam["id"]},
    ).status_code == 403
    assert api.delete(
        f"/api/venues/{venue_id}/floors/{floor_id}/cameras/{cam['id']}",
        headers=viewer_csrf,
    ).status_code == 403
    assert api.post(f"/api/venues/{venue_id}/events", headers=viewer_csrf, json={"name": "E"}).status_code == 403
    assert api.patch(
        f"/api/venues/{venue_id}/events/{event_id}", headers=viewer_csrf, json={"name": "E2"},
    ).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}/events/{event_id}", headers=viewer_csrf).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=viewer_csrf,
        json={"status": "active"},
    ).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/sessions",
        headers=viewer_csrf,
        json={"session_id": str(uuid4())},
    ).status_code == 403
    assert api.delete(
        f"/api/venues/{venue_id}/events/{event_id}/sessions/{uuid4()}",
        headers=viewer_csrf,
    ).status_code == 403

    # Also verify viewer-owned venue allows viewer GETs while still rejecting all mutations with 403
    admin_csrf = _login(api, "admin-sec")
    viewer_venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Viewer Visible Venue", "owner_username": "viewer-owner"},
    ).json()
    viewer_csrf = _login(api, "viewer-owner")
    assert api.get(f"/api/venues/{viewer_venue['id']}").status_code == 200
    assert api.patch(
        f"/api/venues/{viewer_venue['id']}", headers=viewer_csrf, json={"name": "X"},
    ).status_code == 403

    # 3. Cross-owner isolation: op-other gets 404 across all venue/floor/floorplan/event/monitoring routes
    op_other_csrf = _login(api, "op-other")
    assert api.get(f"/api/venues/{venue_id}").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors/{floor_id}").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/image").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/revisions").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/revisions/{rev['id']}").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/cameras").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/events").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/events/{event_id}").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/monitoring").status_code == 404
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_other_csrf,
        json={"status": "active"},
    ).status_code == 404
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/sessions",
        headers=op_other_csrf,
        json={"session_id": str(uuid4())},
    ).status_code == 404

    # 4. Operator RBAC on owned venue: admin CRUD/upload/assign -> 403, cancelled -> 403, active/completed + bind -> 200
    op_csrf = _login(api, "op-owner")
    assert api.post("/api/venues", headers=op_csrf, json={"name": "Nope"}).status_code == 403
    assert api.patch(f"/api/venues/{venue_id}", headers=op_csrf, json={"name": "Nope"}).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}", headers=op_csrf).status_code == 403
    assert api.post(f"/api/venues/{venue_id}/floors", headers=op_csrf, json={"name": "Nope"}).status_code == 403
    assert api.patch(
        f"/api/venues/{venue_id}/floors/{floor_id}", headers=op_csrf, json={"name": "Nope"},
    ).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}/floors/{floor_id}", headers=op_csrf).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=op_csrf,
        files={"file": ("p.png", _make_png_dims(128, 128), "image/png")},
    ).status_code == 403
    assert api.put(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/annotations",
        headers=op_csrf,
        json={"expected_revision_id": rev["id"], "zones": []},
    ).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/cameras",
        headers=op_csrf,
        json={"camera_id": cam["id"]},
    ).status_code == 403
    assert api.delete(
        f"/api/venues/{venue_id}/floors/{floor_id}/cameras/{cam['id']}",
        headers=op_csrf,
    ).status_code == 403
    assert api.post(f"/api/venues/{venue_id}/events", headers=op_csrf, json={"name": "Nope"}).status_code == 403
    assert api.patch(
        f"/api/venues/{venue_id}/events/{event_id}", headers=op_csrf, json={"name": "Nope"},
    ).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}/events/{event_id}", headers=op_csrf).status_code == 403

    # Restricted transitions: 'cancelled' is admin-only (403 for operator); 'archived' is not in schema (422)
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_csrf,
        json={"status": "cancelled"},
    ).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_csrf,
        json={"status": "archived"},
    ).status_code == 422

    # Owned active/completed transition + live session bind/unbind succeed (200/204)
    live_sess = api.post("/api/live/sessions", headers=op_csrf, json={"source_id": "gate_north.mp4"})
    assert live_sess.status_code == 201, live_sess.text
    sid = live_sess.json()["id"]

    bind_res = api.post(
        f"/api/venues/{venue_id}/events/{event_id}/sessions",
        headers=op_csrf,
        json={"session_id": sid, "camera_id": cam["id"]},
    )
    assert bind_res.status_code == 200, bind_res.text
    assert bind_res.json()["bound_sessions"][0]["session_id"] == sid

    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_csrf,
        json={"status": "active"},
    ).status_code == 200
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_csrf,
        json={"status": "completed"},
    ).status_code == 200
    assert api.delete(
        f"/api/venues/{venue_id}/events/{event_id}/sessions/{sid}",
        headers=op_csrf,
    ).status_code == 204

    with sqlite3.connect(sec_env["db"]) as conn:
        audit_events = {row[0] for row in conn.execute("SELECT event FROM audit").fetchall()}
        assert {
            "venue_created",
            "venue_floor_created",
            "venue_floorplan_uploaded",
            "venue_event_created",
            "venue_event_session_bound",
            "venue_event_active",
            "venue_event_completed",
            "venue_event_session_unbound",
        }.issubset(audit_events)


def test_immutable_floorplan_revisions_and_historical_camera_provenance(api: TestClient) -> None:
    """Ensure older floorplan revisions/images stay immutable and deleted cameras retain assignment history."""
    admin_csrf = _login(api, "admin-sec")
    cam = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "North Gate Cam", "source_id": "gate_north.mp4", "owner_username": "op-owner"},
    ).json()
    venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Provenance Arena", "owner_username": "op-owner"},
    ).json()
    floor = api.post(
        f"/api/venues/{venue['id']}/floors",
        headers=admin_csrf,
        json={"name": "Main Bowl", "level_order": 1},
    ).json()
    event = api.post(
        f"/api/venues/{venue['id']}/events",
        headers=admin_csrf,
        json={"name": "Opening Match", "floor_id": floor["id"]},
    ).json()

    # Revision 1: PNG upload
    rev1 = api.post(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan",
        headers=admin_csrf,
        files={"file": ("v1.png", _make_png_with_exif_and_trailer(200, 140), "image/png")},
        data={"note": "v1 png"},
    ).json()
    assert rev1["revision_number"] == 1

    # Revision 2: Annotation edit (zone + camera marker with FoV disclaimer)
    zone_id = str(uuid4())
    rev2_res = api.put(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan/annotations",
        headers=admin_csrf,
        json={
            "expected_revision_id": rev1["id"],
            "zones": [
                {
                    "id": zone_id,
                    "name": "Concourse Queue",
                    "kind": "queue",
                    "points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
                    "capacity": 200,
                }
            ],
            "camera_markers": [
                {
                    "camera_id": cam["id"],
                    "x": 0.25,
                    "y": 0.25,
                    "label": "North Gate Cam",
                    "fov": {"heading_deg": 120.0, "spread_deg": 65.0, "radius_norm": 0.2},
                }
            ],
            "note": "v2 markers",
        },
    )
    assert rev2_res.status_code == 200, rev2_res.text
    rev2 = rev2_res.json()
    assert rev2["revision_number"] == 2
    assert rev2["image_id"] == rev1["image_id"]

    # Revision 3: Second image upload (JPEG)
    rev3 = api.post(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan",
        headers=admin_csrf,
        files={"file": ("v2.jpg", _make_jpeg_with_exif_and_trailer(320, 240), "image/jpeg")},
        data={"note": "v3 jpeg", "expected_revision_id": rev2["id"]},
    ).json()
    assert rev3["revision_number"] == 3
    assert rev3["parent_revision_id"] == rev2["id"]
    assert rev3["image_id"] != rev1["image_id"]

    # Historical revision 1 & 2 still resolve accurately to older PNG image and annotations
    hist_rev1 = api.get(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan/revisions/{rev1['id']}"
    ).json()
    assert hist_rev1["annotations"]["zones"] == []
    assert hist_rev1["image"]["media_type"] == "image/png"
    img_v1 = api.get(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan/image?revision_id={rev1['id']}"
    )
    assert img_v1.status_code == 200
    assert img_v1.headers["content-type"] == "image/png"

    hist_rev2 = api.get(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan/revisions/{rev2['id']}"
    ).json()
    assert hist_rev2["annotations"]["zones"][0]["id"] == zone_id
    assert hist_rev2["annotations"]["camera_markers"][0]["fov"]["disclaimer"] == FOV_DISCLAIMER
    assert hist_rev2["annotations"]["camera_markers"][0]["camera_deleted"] is False

    img_v3 = api.get(f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan/image")
    assert img_v3.status_code == 200
    assert img_v3.headers["content-type"] == "image/jpeg"

    # Camera assignment -> unassignment -> deletion retains historical provenance
    assigned = api.post(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/cameras",
        headers=admin_csrf,
        json={"camera_id": cam["id"], "event_id": event["id"], "label": "North Entry"},
    )
    assert assigned.status_code == 201, assigned.text
    assign_id = assigned.json()["id"]

    unassigned = api.delete(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/cameras/{assign_id}",
        headers=admin_csrf,
    )
    assert unassigned.status_code == 200
    assert unassigned.json()["active"] is False
    assert unassigned.json()["unassigned_by"] == "admin-sec"
    assert unassigned.json()["unassigned_at"] is not None

    assert api.delete(f"/api/cameras/{cam['id']}", headers=admin_csrf).status_code == 204

    active_only = api.get(f"/api/venues/{venue['id']}/cameras").json()
    assert active_only == []

    historical = api.get(f"/api/venues/{venue['id']}/cameras?include_historical=true").json()
    assert len(historical) == 1
    assert historical[0]["id"] == assign_id
    assert historical[0]["active"] is False
    assert historical[0]["camera_deleted"] is True
    assert historical[0]["camera_name_snapshot"] == "North Gate Cam"
    assert historical[0]["camera_name"] == "North Gate Cam"
    assert historical[0]["event_id"] == event["id"]

    # Historical floorplan revision marker also reflects deleted camera without losing placement
    rev2_after_delete = api.get(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan/revisions/{rev2['id']}"
    ).json()
    marker_after = rev2_after_delete["annotations"]["camera_markers"][0]
    assert marker_after["camera_deleted"] is True
    assert marker_after["label"] == "North Gate Cam"
    assert marker_after["x"] == pytest.approx(0.25)


def test_safe_deletion_conflict_preserves_rows_and_files(
    api: TestClient,
    sec_env: dict[str, Path],
) -> None:
    """Deleting a venue/floor/event bound to an active live session returns 409 and preserves rows & files."""
    admin_csrf = _login(api, "admin-sec")
    cam = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Live Bound Cam", "source_id": "gate_north.mp4", "owner_username": "op-owner"},
    ).json()
    venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Safe Delete Venue", "owner_username": "op-owner"},
    ).json()
    floor = api.post(
        f"/api/venues/{venue['id']}/floors",
        headers=admin_csrf,
        json={"name": "Level 1"},
    ).json()
    api.post(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/floorplan",
        headers=admin_csrf,
        files={"file": ("safe.png", _make_png_dims(160, 120), "image/png")},
    )
    event = api.post(
        f"/api/venues/{venue['id']}/events",
        headers=admin_csrf,
        json={"name": "Active Show", "floor_id": floor["id"]},
    ).json()
    api.post(
        f"/api/venues/{venue['id']}/floors/{floor['id']}/cameras",
        headers=admin_csrf,
        json={"camera_id": cam["id"], "event_id": event["id"]},
    )

    stored_before = list(sec_env["floorplans"].iterdir())
    assert len(stored_before) == 1
    image_file = stored_before[0]

    # Start camera monitoring session and bind an independent live session to completed event
    assert api.post(f"/api/cameras/{cam['id']}/start", headers=admin_csrf).status_code == 200
    op_csrf = _login(api, "op-owner")
    extra_sess = api.post("/api/live/sessions", headers=op_csrf, json={"source_id": "gate_south.mp4"}).json()
    assert api.post(
        f"/api/venues/{venue['id']}/events/{event['id']}/sessions",
        headers=op_csrf,
        json={"session_id": extra_sess["id"]},
    ).status_code == 200
    assert api.post(
        f"/api/venues/{venue['id']}/events/{event['id']}/transition",
        headers=op_csrf,
        json={"status": "active"},
    ).status_code == 200
    assert api.post(
        f"/api/venues/{venue['id']}/events/{event['id']}/transition",
        headers=op_csrf,
        json={"status": "completed"},
    ).status_code == 200

    admin_csrf = _login(api, "admin-sec")
    try:
        # Even after event is completed, active live session blocks deletion of event, floor, and venue
        assert api.delete(
            f"/api/venues/{venue['id']}/events/{event['id']}", headers=admin_csrf,
        ).status_code == 409
        assert api.delete(
            f"/api/venues/{venue['id']}/floors/{floor['id']}", headers=admin_csrf,
        ).status_code == 409
        assert api.delete(f"/api/venues/{venue['id']}", headers=admin_csrf).status_code == 409

        # Confirm all rows and image file remain intact
        assert image_file.is_file()
        assert api.get(f"/api/venues/{venue['id']}").status_code == 200
        assert api.get(f"/api/venues/{venue['id']}/floors/{floor['id']}").status_code == 200
        assert api.get(f"/api/venues/{venue['id']}/events/{event['id']}").status_code == 200
    finally:
        api.post(f"/api/cameras/{cam['id']}/stop", headers=admin_csrf)
        api.post(f"/api/live/sessions/{extra_sess['id']}/stop", headers=admin_csrf)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            cam_state = api.get(f"/api/cameras/{cam['id']}").json()["diagnostics"]["session_state"]
            sess_state = api.get(f"/api/live/sessions/{extra_sess['id']}").json()["state"]
            if cam_state in {"stopped", "completed", "failed"} and sess_state in {"stopped", "completed", "failed"}:
                break
            time.sleep(0.1)

    # Once all active sessions stop, deletion succeeds and cleans up unreferenced media post-commit
    assert api.delete(f"/api/venues/{venue['id']}", headers=admin_csrf).status_code == 204
    assert api.get(f"/api/venues/{venue['id']}").status_code == 404
    assert not image_file.exists()


def test_monitoring_scientific_rigor_camera_filter_and_credential_redaction(api: TestClient) -> None:
    """Validate isolated per-camera monitoring, zero summation/distance keys, scoped /api/cameras, and no secret leaks."""
    admin_csrf = _login(api, "admin-sec")

    # Register calibrated replay camera and uncalibrated RTSP camera containing secret credentials in env
    cam_cal = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Calibrated North",
            "source_id": "gate_north.mp4",
            "owner_username": "op-owner",
            "config": {
                "calibration": {
                    "image_points": [[10, 10], [80, 10], [80, 60], [10, 60]],
                    "world_points_m": [[0, 0], [4, 0], [4, 3], [0, 3]],
                }
            },
        },
    ).json()
    cam_rtsp = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Uncalibrated RTSP",
            "source_id": "rtsp_secret_cam",
            "owner_username": "op-owner",
        },
    ).json()

    venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Scientific Hub", "owner_username": "op-owner"},
    ).json()
    f1 = api.post(f"/api/venues/{venue['id']}/floors", headers=admin_csrf, json={"name": "Floor 1"}).json()
    f2 = api.post(f"/api/venues/{venue['id']}/floors", headers=admin_csrf, json={"name": "Floor 2"}).json()
    ev1 = api.post(
        f"/api/venues/{venue['id']}/events",
        headers=admin_csrf,
        json={"name": "Floor 1 Event", "floor_id": f1["id"]},
    ).json()

    api.post(
        f"/api/venues/{venue['id']}/floors/{f1['id']}/cameras",
        headers=admin_csrf,
        json={"camera_id": cam_cal["id"], "event_id": ev1["id"], "label": "F1 North"},
    )
    api.post(
        f"/api/venues/{venue['id']}/floors/{f2['id']}/cameras",
        headers=admin_csrf,
        json={"camera_id": cam_rtsp["id"], "label": "F2 RTSP"},
    )

    # /api/cameras scoping & cross-owner / mismatched 404s
    sources_res = api.get("/api/cameras/sources")
    assert sources_res.status_code == 200
    assert "SuperSecret99" not in sources_res.text
    assert "rtsp://" not in sources_res.text

    cams_all = api.get(f"/api/cameras?venue_id={venue['id']}")
    assert cams_all.status_code == 200
    assert {c["id"] for c in cams_all.json()["cameras"]} == {cam_cal["id"], cam_rtsp["id"]}
    assert "SuperSecret99" not in cams_all.text
    assert "svc_user" not in cams_all.text
    assert "rtsp://" not in cams_all.text

    cams_combo = api.get(
        f"/api/cameras?venue_id={venue['id']}&floor_id={f1['id']}&event_id={ev1['id']}"
    )
    assert cams_combo.status_code == 200
    assert [c["id"] for c in cams_combo.json()["cameras"]] == [cam_cal["id"]]

    # Mismatched floor_id + event_id and nonexistent UUIDs return 404
    assert api.get(f"/api/cameras?floor_id={f2['id']}&event_id={ev1['id']}").status_code == 404
    assert api.get(f"/api/cameras?venue_id={uuid4()}").status_code == 404
    assert api.get(f"/api/cameras?floor_id={uuid4()}").status_code == 404
    assert api.get(f"/api/cameras?event_id={uuid4()}").status_code == 404

    _login(api, "op-other")
    assert api.get(f"/api/cameras?venue_id={venue['id']}").status_code == 404
    assert api.get(f"/api/cameras?floor_id={f1['id']}").status_code == 404
    assert api.get(f"/api/cameras?event_id={ev1['id']}").status_code == 404

    # Monitoring payload scientific rigor & credential redaction
    _login(api, "op-owner")
    mon_res = api.get(f"/api/venues/{venue['id']}/monitoring")
    assert mon_res.status_code == 200, mon_res.text
    mon = mon_res.json()
    assert mon["notice"] == VENUE_MONITORING_NOTICE
    assert mon["fov_disclaimer"] == FOV_DISCLAIMER
    assert mon["aggregation_policy"] == "per_camera_isolated"
    assert mon["summation_prohibited"] is True
    assert "SuperSecret99" not in mon_res.text
    assert "svc_user" not in mon_res.text
    assert "rtsp://" not in mon_res.text

    all_keys = _collect_all_keys(mon)
    assert all_keys.isdisjoint(_FORBIDDEN_SCIENTIFIC_KEYS)

    by_cam = {entry["camera_id"]: entry for entry in mon["cameras"]}
    assert by_cam[cam_cal["id"]]["calibration"]["calibrated"] is True
    assert by_cam[cam_cal["id"]]["calibration"]["frame"] == "per_camera_ground_plane"
    assert by_cam[cam_cal["id"]]["camera"]["status"] == "registered"
    assert by_cam[cam_rtsp["id"]]["calibration"]["calibrated"] is False
    assert by_cam[cam_rtsp["id"]]["calibration"]["frame"] == "uncalibrated_image_pixels"
    assert by_cam[cam_rtsp["id"]]["camera"]["status"] == "registered"
