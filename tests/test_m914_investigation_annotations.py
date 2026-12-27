"""Regression coverage for immutable evidence and authored investigation notes."""

from collections.abc import Iterator
import csv
import io
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from crowdflow_dna.api import investigation_archive
from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.investigation_exports import _pdf_lines
from crowdflow_dna.api.security import Identity, SecurityStore, security_store

_PASSWORD = "Investigation Fixture 123!"
_ANCHOR = {"source_timestamp_s": 2.25, "source_frame_index": 13, "epoch": 2}


@pytest.fixture
def investigation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, SecurityStore, str]]:
    """Use real authentication and storage with a controlled archive timeline."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    store = security_store()
    store.create_user("review-admin", "admin", _PASSWORD, bootstrap=True)
    for username, role in (("review-owner", "operator"), ("review-other", "operator"), ("review-viewer", "viewer")):
        store.create_user(username, role, _PASSWORD, actor="review-admin")
    artifact = str(uuid4())
    store.claim("live", artifact, "review-owner")

    def detail(identity: Identity, kind: Any, identifier: str, *, start_s: float, limit: int) -> dict:
        item = investigation_archive.artifact_metadata(identity, kind, identifier)
        frames = [{"source_time_s": 2.25, "media_time_s": 1.5, "source_frame_index": 13, "epoch": 2,
                   "occupancy": 8, "valid": True, "gap_before": True, "geometry_revision": 1, "gate_revision": None}]
        return {"artifact": item, "media": {"state": "ready", "mapping_state": "verified"},
                "source_clock": "session_receipt",
                "timeline": [row for row in frames if row["source_time_s"] >= start_s][:limit],
                "comparison": None, "geometry_revisions": [{"revision": 1, "shapes": []}],
                "gate_revisions": [{"revision": 1, "gate_revision": 2, "gates": None, "unavailable": True}], "events": [],
                "linked_evidence": {"queue_reports": [], "predictive_url": None},
                "limitations": ["Experimental predictions are separate."], "has_more": False, "next_start_s": None}

    monkeypatch.setattr(investigation_archive, "artifact_detail", detail, raising=False)
    with TestClient(create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client, store, f"/api/investigation/live/{artifact}"


def _login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert response.status_code == 200, response.text
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def test_annotation_lifecycle_provenance_and_owner_isolation(
    investigation: tuple[TestClient, SecurityStore, str],
) -> None:
    """Assert CSRF, viewer isolation, exact anchors and optimistic updates."""
    client, store, base = investigation
    route = f"{base}/annotations"
    assert client.get(route).status_code == 401
    headers = _login(client, "review-owner")
    body = {"kind": "bookmark", "text": "Queue entry", "anchor": _ANCHOR}
    assert client.post(route, json=body).status_code == 403
    assert client.post(route, json={**body, "anchor": {**_ANCHOR, "epoch": 1}}, headers=headers).status_code == 409
    forged = {**body, "anchor": {**_ANCHOR, "media_us": 0}}
    assert client.post(route, json=forged, headers=headers).status_code == 422
    created = client.post(route, json=body, headers=headers)
    assert created.status_code == 201, created.text
    saved = created.json()
    assert saved["anchor"] == {**_ANCHOR, "media_us": 1_500_000, "provenance": "exact_observation"}
    assert len(client.get(route, params={"q": "queue"}).json()["annotations"]) == 1
    assert client.get(route, params={"q": "unrelated"}).json()["annotations"] == []
    bookmark = f"{route}/{saved['id']}"
    updated = client.patch(bookmark, json={**body, "text": "Queue exits", "expected_version": 1}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["version"] == 2 and updated.json()["anchor"] == saved["anchor"]
    assert client.patch(bookmark, json={**body, "expected_version": 1}, headers=headers).status_code == 409
    assert client.delete(f"{bookmark}?expected_version=1", headers=headers).status_code == 409

    manual = client.post(route, json={**body, "anchor": {"source_timestamp_s": 2.25}}, headers=headers).json()
    assert manual["anchor"]["media_us"] is None and manual["anchor"]["provenance"] == "operator_source_time"
    _login(client, "review-other")
    assert client.get(route).status_code == 404
    assert client.get(f"{base}/bundle.json").status_code == 404

    viewer_artifact = str(uuid4())
    store.claim("live", viewer_artifact, "review-viewer")
    headers = _login(client, "review-viewer")
    viewer_route = f"/api/investigation/live/{viewer_artifact}/annotations"
    assert client.get(viewer_route).status_code == 200
    assert client.post(viewer_route, json=body, headers=headers).status_code == 403
    headers = _login(client, "review-owner")
    assert client.delete(f"{bookmark}?expected_version=2", headers=headers).status_code == 204
    store.remove_artifact("live", base.rsplit("/", 1)[-1], "review-owner", "recording_deleted")
    with store._connect() as db:
        assert db.execute("SELECT count(*) FROM investigation_annotations").fetchone()[0] == 0


def test_bundle_formats_preserve_bounded_source_provenance(
    investigation: tuple[TestClient, SecurityStore, str],
) -> None:
    """Download stable owned evidence and prevent formula cells on spreadsheet import."""
    client, _, base = investigation
    headers = _login(client, "review-owner")
    response = client.post(f"{base}/annotations", headers=headers, json={
        "kind": "note", "text": '=1+2 near rtsp://example:user@camera.invalid/core',
    })
    assert response.status_code == 201, response.text
    assert "rtsp://" not in response.json()["text"]
    raw = client.get(f"{base}/bundle.json")
    assert raw.status_code == 200
    assert raw.content == client.get(f"{base}/bundle.json").content
    report = raw.json()
    assert report["schema_version"] == 1
    assert report["window"]["source_clock"] == "session_receipt"
    assert report["evidence"]["timeline"][0]["media_time_s"] == 1.5
    assert report["evidence"]["geometry_revisions"] == [{"revision": 1, "shapes": []}]
    assert report["annotations"][0]["anchor"] is None
    grid = client.get(f"{base}/bundle.csv")
    assert grid.status_code == 200 and "'=1+2" in grid.text
    assert "observation,live," in grid.text
    assert "gate_revision,live," in grid.text
    paper = client.get(f"{base}/bundle.pdf")
    assert paper.status_code == 200 and paper.content.startswith(b"%PDF-")
    assert paper.content == client.get(f"{base}/bundle.pdf").content
    assert client.get(f"{base}/bundle.json", params={"limit": 241}).status_code == 422


def test_bundle_exports_expose_measurement_provenance_and_basis_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CSV, JSON, and PDF bundles expose occupancy_basis, source_clock, counting_mode, and basis transitions."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "sec.sqlite3"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    store = security_store()
    store.create_user("exp-admin", "admin", _PASSWORD, bootstrap=True)
    store.create_user("exp-owner", "operator", _PASSWORD, actor="exp-admin")
    artifact = str(uuid4())
    store.claim("live", artifact, "exp-owner")
    rec_dir = tmp_path / "recordings" / artifact
    rec_dir.mkdir(parents=True)
    manifest = {
        "id": artifact, "camera_id": str(uuid4()), "state": "completed", "created_at": 1700000000,
        "source": {"id": "replay:control"},
        "config": {"sampling": "fixed", "interval": 1, "counting_mode": "hybrid"},
        "metadata": {"width": 32, "height": 32, "timestamp_origin": "frame_receipt"},
    }
    (rec_dir / "session.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = [
        {"observation": 1, "source_frame_index": 1, "epoch": 1, "timestamp_s": 5.0,
         "occupancy_basis": "active_tracks", "active_tracks": 6, "valid": True, "geometry_revision": 1},
        {"observation": 2, "source_frame_index": 2, "epoch": 1, "timestamp_s": 5.25,
         "occupancy_basis": "density_assisted", "estimated_count": 19, "valid": True, "geometry_revision": 1},
    ]
    (rec_dir / "observations.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    with TestClient(create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        _login(client, "exp-owner")
        base = f"/api/investigation/live/{artifact}"
        bundle = client.get(f"{base}/bundle.json").json()
        assert bundle["evidence"]["source_clock"] == "session_receipt"
        assert bundle["evidence"]["counting_mode"] == "hybrid"
        assert bundle["evidence"]["measurement_provenance"]["mixed_basis"] is True
        assert bundle["evidence"]["comparison"]["available"] is False
        assert bundle["evidence"]["timeline"][1]["gap_before"] is True
        assert bundle["evidence"]["timeline"][1]["basis_transition"] == "active_tracks->density_assisted"

        csv_resp = client.get(f"{base}/bundle.csv")
        assert csv_resp.status_code == 200
        csv_rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        obs_rows = [row for row in csv_rows if row["record_type"] == "observation"]
        assert [row["occupancy_basis"] for row in obs_rows] == ["active_tracks", "density_assisted"]
        assert "clock=session_receipt" in obs_rows[0]["provenance"]
        assert "basis=active_tracks" in obs_rows[0]["provenance"]
        assert "mode=hybrid" in obs_rows[0]["provenance"]
        assert "continuity_break" in obs_rows[1]["provenance"]
        assert "transition=active_tracks->density_assisted" in obs_rows[1]["provenance"]

        pdf_resp = client.get(f"{base}/bundle.pdf")
        assert pdf_resp.status_code == 200 and pdf_resp.content.startswith(b"%PDF-")
        pdf_text = "\n".join(_pdf_lines(bundle))
        assert "Source clock provenance · session_receipt" in pdf_text
        assert "Counting mode · hybrid" in pdf_text
        assert "Observed occupancy bases · active_tracks, density_assisted" in pdf_text
        assert "WARNING: Multiple occupancy counting bases appear in this window" in pdf_text
        assert "basis active_tracks" in pdf_text
        assert "basis density_assisted" in pdf_text
        assert "continuity break" in pdf_text
        assert "basis transition active_tracks->density_assisted" in pdf_text
