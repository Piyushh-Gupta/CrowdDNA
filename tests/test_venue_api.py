"""M9.10 API integration tests for Venue, Floorplan, Event, Camera filtering, RBAC, and Monitoring."""

from __future__ import annotations

import io
import sqlite3
import time
from pathlib import Path
from typing import Iterator
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin


def _write_clip(path: Path, *, frames: int = 16, width: int = 96, height: int = 72, fps: float = 12.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            x = 12 + (idx * 2) % 48
            cv2.rectangle(img, (x, 12), (x + 18, 56), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _png_with_metadata(width: int = 160, height: int = 120) -> bytes:
    img = Image.new("RGB", (width, height), color=(32, 110, 180))
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "SensitiveInternalTool")
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue() + b"<!--trailing-->"


def _login(client: TestClient, username: str, password: str = "OperatorPass#123!") -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


@pytest.fixture()
def venue_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Path]]:
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_a.mp4")
    _write_clip(replay_root / "gate_b.mp4")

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
    monkeypatch.delenv("CROWDDNA_MAX_LIVE_SESSIONS", raising=False)

    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.live.admission as adm_mod
    import crowdflow_dna.live.session as sess_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m910", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("operator-a", "operator", "OperatorPass#123!", actor="admin-m910")
    store.create_user("operator-b", "operator", "OperatorPass#123!", actor="admin-m910")
    store.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-m910")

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
def api(venue_env: dict[str, Path]) -> Iterator[TestClient]:
    import crowdflow_dna.api.app as app_mod

    app = app_mod.create_app()
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def test_venue_rbac_ownership_and_event_lifecycle(api: TestClient, venue_env: dict[str, Path]) -> None:
    """Enforce admin/operator/viewer RBAC, cross-owner 404 isolation, event transitions, and audit logs."""
    admin_csrf = _login(api, "admin-m910")
    venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Station North", "venue_type": "transit_station", "owner_username": "operator-a"},
    )
    assert venue.status_code == 201, venue.text
    venue_id = venue.json()["id"]

    floor = api.post(
        f"/api/venues/{venue_id}/floors",
        headers=admin_csrf,
        json={"name": "Main Concourse", "level_order": 0},
    )
    assert floor.status_code == 201, floor.text
    floor_id = floor.json()["id"]

    event = api.post(
        f"/api/venues/{venue_id}/events",
        headers=admin_csrf,
        json={"name": "Evening Commute", "floor_id": floor_id, "expected_attendance": 4000},
    )
    assert event.status_code == 201, event.text
    event_id = event.json()["id"]

    # Viewer: owner-scoped read allowed, all mutations 403
    _login(api, "admin-m910")  # ensure separate session test below
    viewer_csrf = _login(api, "viewer-a")
    assert api.get("/api/venues").json()["venues"] == []  # viewer-a does not own operator-a's venue
    assert api.get(f"/api/venues/{venue_id}").status_code == 404
    assert api.post("/api/venues", headers=viewer_csrf, json={"name": "Nope"}).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=viewer_csrf,
        json={"status": "active"},
    ).status_code == 403

    # Cross-owner operator-b gets 404 on operator-a's resources
    op_b_csrf = _login(api, "operator-b")
    assert api.get("/api/venues").json()["venues"] == []
    assert api.get(f"/api/venues/{venue_id}").status_code == 404
    assert api.get(f"/api/venues/{venue_id}/floors/{floor_id}").status_code == 404
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_b_csrf,
        json={"status": "active"},
    ).status_code == 404

    # Owner operator-a: reads allowed, admin CRUD 403, transitions & session bind allowed
    op_a_csrf = _login(api, "operator-a")
    assert len(api.get("/api/venues").json()["venues"]) == 1
    assert api.get(f"/api/venues/{venue_id}").status_code == 200
    assert api.post("/api/venues", headers=op_a_csrf, json={"name": "Denied"}).status_code == 403
    assert api.patch(f"/api/venues/{venue_id}", headers=op_a_csrf, json={"name": "Denied"}).status_code == 403
    assert api.delete(f"/api/venues/{venue_id}", headers=op_a_csrf).status_code == 403
    assert api.post(f"/api/venues/{venue_id}/floors", headers=op_a_csrf, json={"name": "Denied"}).status_code == 403
    assert api.post(f"/api/venues/{venue_id}/events", headers=op_a_csrf, json={"name": "Denied"}).status_code == 403
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_a_csrf,
        json={"status": "cancelled"},
    ).status_code == 403

    # Operator transitions planned -> active -> completed and binds a live session
    live_sess = api.post("/api/live/sessions", headers=op_a_csrf, json={"source_id": "gate_a.mp4"})
    assert live_sess.status_code == 201, live_sess.text
    sid = live_sess.json()["id"]

    bound = api.post(
        f"/api/venues/{venue_id}/events/{event_id}/sessions",
        headers=op_a_csrf,
        json={"session_id": sid},
    )
    assert bound.status_code == 200, bound.text
    assert bound.json()["bound_sessions"][0]["session_id"] == sid

    activated = api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_a_csrf,
        json={"status": "active"},
    )
    assert activated.status_code == 200
    assert activated.json()["status"] == "active"

    completed = api.post(
        f"/api/venues/{venue_id}/events/{event_id}/transition",
        headers=op_a_csrf,
        json={"status": "completed"},
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"

    # Cannot bind to completed event
    assert api.post(
        f"/api/venues/{venue_id}/events/{event_id}/sessions",
        headers=op_a_csrf,
        json={"session_id": sid},
    ).status_code == 409

    # Audit log recorded venue_* events
    with sqlite3.connect(venue_env["db"]) as conn:
        events = {row[0] for row in conn.execute("SELECT event FROM audit").fetchall()}
        assert {
            "venue_created",
            "venue_floor_created",
            "venue_event_created",
            "venue_event_session_bound",
            "venue_event_active",
            "venue_event_completed",
        }.issubset(events)


def test_floorplan_upload_boundary_headers_annotations_and_conflicts(api: TestClient) -> None:
    """Validate AccessBoundary size limits, SVG/oversize rejection, stripped image headers, and 409 guards."""
    admin_csrf = _login(api, "admin-m910")
    venue_id = api.post("/api/venues", headers=admin_csrf, json={"name": "Plaza"}).json()["id"]
    floor_id = api.post(
        f"/api/venues/{venue_id}/floors", headers=admin_csrf, json={"name": "Ground"}
    ).json()["id"]

    # Non-floorplan endpoints stay bounded at 64 KiB
    oversized_json = api.patch(
        f"/api/venues/{venue_id}",
        headers=admin_csrf,
        json={"description": "x" * 70_000},
    )
    assert oversized_json.status_code == 413

    # Reject SVG upload on floorplan endpoint
    svg_res = api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=admin_csrf,
        files={"file": ("plan.svg", b"<svg xmlns='http://www.w3.org/2000/svg'/>", "image/svg+xml")},
    )
    assert svg_res.status_code == 415

    # Reject > 10 MiB payload on floorplan endpoint
    too_big = api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=admin_csrf,
        files={"file": ("huge.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * (10 * 1024 * 1024 + 100), "image/png")},
    )
    assert too_big.status_code == 413

    # Upload valid PNG (larger than 64 KiB to prove AccessBoundary permits up to 10 MiB)
    large_enough_png = _png_with_metadata(512, 512)
    uploaded = api.post(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan",
        headers=admin_csrf,
        files={"file": ("floor.png", large_enough_png, "image/png")},
        data={"note": "v1"},
    )
    assert uploaded.status_code == 201, uploaded.text
    rev1 = uploaded.json()
    assert rev1["revision_number"] == 1

    # Serve sanitized image with security headers and stripped metadata
    img_res = api.get(f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/image")
    assert img_res.status_code == 200
    assert img_res.headers["x-content-type-options"] == "nosniff"
    assert img_res.headers["cache-control"] == "private, no-store"
    assert b"SensitiveInternalTool" not in img_res.content
    assert b"<!--trailing-->" not in img_res.content

    # Self-intersecting polygon rejected with 422
    bad_poly = api.put(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/annotations",
        headers=admin_csrf,
        json={
            "expected_revision_id": rev1["id"],
            "zones": [
                {
                    "id": str(uuid4()),
                    "name": "Bowtie",
                    "points": [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]],
                }
            ],
        },
    )
    assert bad_poly.status_code == 422

    # Valid annotation save creates revision 2, stale revision returns 409
    cam_id = str(uuid4())
    saved_ann = api.put(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/annotations",
        headers=admin_csrf,
        json={
            "expected_revision_id": rev1["id"],
            "zones": [
                {
                    "id": str(uuid4()),
                    "name": "Entry Zone",
                    "kind": "entry",
                    "points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
                    "capacity": 80,
                }
            ],
            "camera_markers": [
                {
                    "camera_id": cam_id,
                    "x": 0.2,
                    "y": 0.2,
                    "fov": {"heading_deg": 45.0, "spread_deg": 70.0, "radius_norm": 0.2},
                }
            ],
        },
    )
    assert saved_ann.status_code == 200, saved_ann.text
    assert saved_ann.json()["revision_number"] == 2
    assert saved_ann.json()["annotations"]["fov_disclaimer"].startswith("Manual visual operator reference")

    stale = api.put(
        f"/api/venues/{venue_id}/floors/{floor_id}/floorplan/annotations",
        headers=admin_csrf,
        json={"expected_revision_id": rev1["id"], "zones": []},
    )
    assert stale.status_code == 409


def test_camera_filtering_safe_delete_and_isolated_monitoring(api: TestClient) -> None:
    """Verify /api/cameras venue/floor/event filters, safe active-session deletion, and non-summation monitoring."""
    admin_csrf = _login(api, "admin-m910")

    cam_a = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "North Gate Cam",
            "source_id": "gate_a.mp4",
            "owner_username": "operator-a",
            "config": {
                "calibration": {
                    "image_points": [[10, 10], [80, 10], [80, 60], [10, 60]],
                    "world_points_m": [[0, 0], [5, 0], [5, 4], [0, 4]],
                }
            },
        },
    ).json()
    cam_b = api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "South Gate Cam",
            "source_id": "gate_b.mp4",
            "owner_username": "operator-a",
        },
    ).json()

    venue = api.post(
        "/api/venues",
        headers=admin_csrf,
        json={"name": "Expo Center", "owner_username": "operator-a"},
    ).json()
    f1 = api.post(f"/api/venues/{venue['id']}/floors", headers=admin_csrf, json={"name": "Hall A"}).json()
    f2 = api.post(f"/api/venues/{venue['id']}/floors", headers=admin_csrf, json={"name": "Hall B"}).json()
    ev = api.post(
        f"/api/venues/{venue['id']}/events",
        headers=admin_csrf,
        json={"name": "Keynote", "floor_id": f1["id"]},
    ).json()

    api.post(
        f"/api/venues/{venue['id']}/floors/{f1['id']}/cameras",
        headers=admin_csrf,
        json={"camera_id": cam_a["id"], "event_id": ev["id"], "label": "N-Gate"},
    )
    api.post(
        f"/api/venues/{venue['id']}/floors/{f2['id']}/cameras",
        headers=admin_csrf,
        json={"camera_id": cam_b["id"], "label": "S-Gate"},
    )

    # Filter /api/cameras by venue_id, floor_id, event_id
    by_venue = api.get(f"/api/cameras?venue_id={venue['id']}").json()["cameras"]
    assert {c["id"] for c in by_venue} == {cam_a["id"], cam_b["id"]}

    by_floor = api.get(f"/api/cameras?floor_id={f1['id']}").json()["cameras"]
    assert [c["id"] for c in by_floor] == [cam_a["id"]]

    by_event = api.get(f"/api/cameras?event_id={ev['id']}").json()["cameras"]
    assert [c["id"] for c in by_event] == [cam_a["id"]]

    # Cross-owner / missing filter entities return 404
    _login(api, "operator-b")
    assert api.get(f"/api/cameras?venue_id={venue['id']}").status_code == 404
    assert api.get(f"/api/cameras?floor_id={f1['id']}").status_code == 404
    assert api.get(f"/api/cameras?event_id={ev['id']}").status_code == 404
    assert api.get(f"/api/cameras?venue_id={uuid4()}").status_code == 404

    # Start monitoring on cam_a, check monitoring isolation and safe delete 409
    admin_csrf = _login(api, "admin-m910")
    started = api.post(f"/api/cameras/{cam_a['id']}/start", headers=admin_csrf)
    assert started.status_code == 200, started.text

    try:
        # Floor & venue deletion blocked by active session on assigned camera
        assert api.delete(f"/api/venues/{venue['id']}/floors/{f1['id']}", headers=admin_csrf).status_code == 409
        assert api.delete(f"/api/venues/{venue['id']}", headers=admin_csrf).status_code == 409

        # Monitoring keeps calibration strictly per-camera and never sums occupancy across cameras
        mon = api.get(f"/api/venues/{venue['id']}/monitoring")
        assert mon.status_code == 200, mon.text
        body = mon.json()
        assert body["aggregation_policy"] == "per_camera_isolated"
        assert body["summation_prohibited"] is True
        assert body["fov_disclaimer"].startswith("Manual visual operator reference")
        assert "total_occupancy" not in body
        assert "total_occupancy" not in body["summary"]
        assert "sum_people_count" not in body["summary"]
        assert body["summary"]["calibrated_cameras"] == 1
        assert body["summary"]["uncalibrated_cameras"] == 1
        by_id = {c["camera_id"]: c for c in body["cameras"]}
        assert by_id[cam_a["id"]]["calibration"]["calibrated"] is True
        assert by_id[cam_a["id"]]["calibration"]["frame"] == "per_camera_ground_plane"
        assert by_id[cam_b["id"]]["calibration"]["calibrated"] is False
        assert by_id[cam_b["id"]]["calibration"]["frame"] == "uncalibrated_image_pixels"
    finally:
        api.post(f"/api/cameras/{cam_a['id']}/stop", headers=admin_csrf)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            cur = api.get(f"/api/cameras/{cam_a['id']}").json()
            if cur["diagnostics"]["session_state"] in {"stopped", "completed", "failed"}:
                break
            time.sleep(0.1)

    # Delete cam_b from registry -> monitoring still hydrates assignment with camera_deleted=True
    assert api.delete(f"/api/cameras/{cam_b['id']}", headers=admin_csrf).status_code == 204
    mon_after = api.get(f"/api/venues/{venue['id']}/monitoring").json()
    deleted_entry = next(c for c in mon_after["cameras"] if c["camera_id"] == cam_b["id"])
    assert deleted_entry["camera_deleted"] is True
    assert deleted_entry["camera"] is None

    # After stopping session, venue deletes cleanly
    assert api.delete(f"/api/venues/{venue['id']}", headers=admin_csrf).status_code == 204
    assert api.get(f"/api/venues/{venue['id']}").status_code == 404
