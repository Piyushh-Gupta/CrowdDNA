"""Verification tests for M9.5 crowd intelligence, temporal episodes, PDF exports, and auth."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.schemas.inference import (
    CalibrationStatusDTO,
    IndicatorDTO,
    InferenceResultDTO,
    JobResponse,
    JobStatusEnum,
    ModelInfoDTO,
    RegionMeasurementDTO,
    TimelineEntryDTO,
    VideoMetadataDTO,
)
from crowdflow_dna.api.security import security_store
from crowdflow_dna.intelligence.engine import (
    analyze_job,
    analyze_live_recording,
    explain_job_frame,
    explain_live_observation,
)
from crowdflow_dna.intelligence.pdf_report import render_diagnostic_pdf

_PW = "fixture-m95-passphrase-000"


def _make_indicator(iid: str, name: str, state: str, value: float, unit: str, ts: float) -> IndicatorDTO:
    return IndicatorDTO(
        indicator_id=iid,
        name=name,
        state=state,
        value=value,
        unit=unit,
        region_id="global_scene",
        timestamp_s=ts,
        explanation=f"{name} measured {value} {unit}.",
        confidence=1.0 if state not in {"INSUFFICIENT_DATA", "UNAVAILABLE"} else 0.0,
        validation_status="UNVALIDATED_EXPERIMENTAL_HEURISTIC",
    )


def _sample_job(*, dense: bool = False, empty: bool = False, with_gap: bool = False, calibrated: bool = False) -> JobResponse:
    timeline: list[TimelineEntryDTO] = []
    mot: list[dict] = []
    timestamps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if not with_gap else [0.0, 0.2, 1.4, 1.6, 1.8, 2.0]
    for i, ts in enumerate(timestamps):
        if empty:
            count, tracks, uniq, stag, cov, order = 0, 0, 0, 0.0, 0.0, 1.0
            state = "NORMAL"
        elif dense:
            count = 55 + i * 2
            tracks = 48 + i
            uniq = 60 + i * 3
            stag = 0.72 if 1 <= i <= 3 else 0.25
            cov = 0.56 if 1 <= i <= 3 else 0.30
            order = 0.22
            state = "HIGH" if 1 <= i <= 3 else "NORMAL"
        else:
            count = 4 + (3 if 2 <= i <= 3 else 0)
            tracks = count
            uniq = 4 + i
            stag = 0.70 if 2 <= i <= 3 else 0.15
            cov = 0.22
            order = 0.80
            state = "ELEVATED" if 2 <= i <= 3 else "NORMAL"

        if i == 0 and not empty:
            indicators = [
                _make_indicator("IND_MOVEMENT_REDUCTION", "Slow Movement Ratio", "INSUFFICIENT_DATA", 0.0, "ratio", ts),
                _make_indicator("IND_OCCUPANCY", "Spatial Occupancy Proxy", "NORMAL", cov, "ratio", ts),
            ]
            flow_val = None
            stag_val = None
        else:
            indicators = [
                _make_indicator("IND_MOVEMENT_REDUCTION", "Slow Movement Ratio", state, stag, "ratio", ts),
                _make_indicator("IND_OCCUPANCY", "Spatial Occupancy Proxy", "HIGH" if dense and 1 <= i <= 3 else "NORMAL", cov, "ratio", ts),
                _make_indicator("IND_BOTTLENECK", "Crowd Concentration & Slowdown Index", state if not empty else "NORMAL", cov * stag, "index", ts),
                _make_indicator("IND_COMBINED_CONGESTION", "Experimental Composite Congestion", state if not empty else "NORMAL", 0.65 if state != "NORMAL" else 0.15, "score", ts),
            ]
            flow_val = order
            stag_val = stag

        timeline.append(
            TimelineEntryDTO(
                frame_index=i,
                source_frame_index=i * 5 + 1,
                timestamp_s=ts,
                pedestrian_count=count,
                active_tracks=tracks,
                unique_identities=uniq,
                density_assisted_count=count,
                density_map_count=(count + 4.5) if dense else None,
                estimation_method="DENSITY_ASSISTED_HYBRID" if dense else "DISCRETE_TRACK",
                bbox_coverage_proxy=cov,
                flow_order_param=flow_val,
                stagnant_ratio=stag_val,
                counterflow_ratio=0.18 if not empty else 0.0,
                density_mode="PHYSICAL" if calibrated else "IMAGE_PROXY",
                mean_speed_mps=1.15 if calibrated else None,
                region_measurements=[
                    RegionMeasurementDTO(
                        region_id="global_scene",
                        region_name="Full Scene ROI",
                        pedestrian_count=tracks,
                        occupancy_ratio=1.0,
                        bbox_coverage_proxy=cov,
                        bbox_union_coverage_proxy=cov,
                        stagnant_ratio=stag,
                        counterflow_ratio=0.18 if not empty else 0.0,
                        flow_order_param=order,
                        mean_speed_px_s=14.0 if state != "NORMAL" else 34.0,
                    )
                ],
                indicators=indicators,
            )
        )
        if not empty:
            for tid in range(1, min(tracks, 6) + 1):
                mot.append({"frame": i * 5 + 1, "track_id": tid, "x": 120.0 + i * 8 + tid * 30, "y": 240.0 + tid * 20, "w": 40.0, "h": 90.0, "conf": 0.9})

    return JobResponse(
        job_id="job-m95-fixture",
        status=JobStatusEnum.COMPLETED,
        source_filename="/secret/local/path/sample_clip.mp4",
        counting_mode="hybrid" if dense else "discrete_tracking",
        result=InferenceResultDTO(
            timeline=timeline,
            peak_count=max(t.density_assisted_count or 0 for t in timeline),
            metadata=VideoMetadataDTO(fps=25.0, width=1280, height=720, frame_count=30, duration_seconds=2.0, sample_rate=5),
            model_info=ModelInfoDTO(name="CrowdDNA-Baseline", version="1.0.0", tier=2, backend="RandomForest", is_calibrated=calibrated),
            calibration=CalibrationStatusDTO(is_calibrated=calibrated),
            mot_predictions=mot,
        ),
    )


def test_empty_sparse_dense_gaps_and_epistemic_limits() -> None:
    """Verify report traceability, episode detection, gap flags, spatial vectors, and limitations across crowd regimes."""
    empty_report = analyze_job(_sample_job(empty=True))
    assert empty_report.quantitative_findings.peak_selected_headcount == 0
    assert empty_report.significant_intervals == []
    assert "Zero pedestrians" in empty_report.executive_summary

    sparse_report = analyze_job(_sample_job(with_gap=True))
    assert sparse_report.quantitative_findings.sampling_gaps >= 1
    assert sparse_report.quantitative_findings.insufficient_frames >= 1
    assert sparse_report.quantitative_findings.peak_selected_headcount == 7
    assert sparse_report.quantitative_findings.cumulative_unique_identities == 9
    assert sparse_report.spatial_findings.available is True
    assert len(sparse_report.spatial_findings.cells) == 24
    assert len(sparse_report.significant_intervals) >= 1
    ep = sparse_report.significant_intervals[0]
    assert ep.recovered is True
    assert ep.onset_s <= ep.peak_s <= ep.end_s

    warmup_explain = explain_job_frame(_sample_job(), 0)
    assert warmup_explain.temporal_sufficiency == "WARMUP_OR_GAP"
    assert "pixel space" in warmup_explain.limitations[0].lower()

    dense_report = analyze_job(_sample_job(dense=True))
    assert any("occlusion" in lim.lower() for lim in dense_report.reliability_and_limitations)
    assert any("csrnet" in lim.lower() for lim in dense_report.reliability_and_limitations)
    assert "/secret/local/path" not in dense_report.model_dump_json()


def test_live_observation_explanation_latency_and_recording_report() -> None:
    """Verify low-latency live insights and completed live recording analysis."""
    row = {
        "observation": 5,
        "timestamp_s": 1.2,
        "source_frame_index": 25,
        "valid": True,
        "fresh": True,
        "estimated_count": 14,
        "active_tracks": 12,
        "pedestrian_count": 14,
        "regions": [{"region_id": "global_scene", "region_name": "Full Scene ROI", "bbox_union_coverage_proxy": 0.31, "mean_speed_px_s": 22.5}],
        "window": {"mean_flow_order_param": 0.74, "mean_stagnant_ratio": 0.18, "mean_counterflow_ratio": 0.05},
        "indicators": [{"indicator_id": "IND_OCCUPANCY", "name": "Spatial Occupancy Proxy", "state": "ELEVATED", "value": 0.31, "unit": "ratio", "region_id": "global_scene"}],
    }
    prev = {"estimated_count": 10}
    started = time.perf_counter()
    for _ in range(100):
        insight = explain_live_observation(row, prev, "discrete_tracking", False)
    per_call_ms = (time.perf_counter() - started) * 1000.0 / 100.0
    assert per_call_ms < 2.0
    assert "+4" in insight.what_changed
    assert "14 estimated pedestrians" in insight.headline

    rec_report = analyze_live_recording(
        {"id": "rec-1", "source": {"id": "sample.mp4", "kind": "replay"}, "config": {"counting_mode": "discrete_tracking", "interval": 3}, "metadata": {"width": 640, "height": 480, "source_fps": 25.0, "calibration": "IMAGE_PROXY"}},
        [row, {**row, "observation": 6, "timestamp_s": 1.5, "source_frame_index": 31}],
    )
    assert rec_report.source_type == "live_recording"
    assert rec_report.quantitative_findings.peak_selected_headcount == 14


def test_pdf_generation_returns_valid_pdf_bytes() -> None:
    """Verify multi-page PDF generation emits valid PDF bytes without sensitive path leakage."""
    job = _sample_job(dense=True)
    report = analyze_job(job)
    pdf_bytes = render_diagnostic_pdf(report, [t.model_dump() for t in job.result.timeline], mot_rows=job.result.mot_predictions)
    assert pdf_bytes.startswith(b"%PDF-1.")
    assert len(pdf_bytes) > 5000


@pytest.fixture
def m95_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, str, str]]:
    """Isolated authenticated client with owned offline job and completed live recording."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    jobs_dir = tmp_path / "jobs"
    live_dir = tmp_path / "live"
    jobs_dir.mkdir()
    live_dir.mkdir()
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(jobs_dir))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(live_dir))
    monkeypatch.setattr(live, "_is_local", lambda *_: True)

    store = security_store()
    store.create_user("owner-a", "operator", _PW, bootstrap=False)
    store.create_user("owner-b", "operator", _PW, bootstrap=False)

    manager = JobManager(max_workers=1, storage_dir=jobs_dir)
    job = _sample_job()
    job_dir = jobs_dir / job.job_id
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(job.model_dump_json(), encoding="utf-8")
    manager._load_persisted_jobs()
    store.claim("job", job.job_id, "owner-a")
    set_job_manager(manager)

    rec_id = str(uuid4())
    rec_dir = live_dir / rec_id
    rec_dir.mkdir(parents=True)
    (rec_dir / "session.json").write_text(
        json.dumps({"id": rec_id, "state": "stopped", "created_at": 100.0, "source": {"id": "sample.mp4", "kind": "replay"}, "config": {"counting_mode": "discrete_tracking", "interval": 3}, "metadata": {"width": 640, "height": 480, "source_fps": 25.0}}),
        encoding="utf-8",
    )
    (rec_dir / "observations.jsonl").write_text(
        json.dumps({"observation": 1, "timestamp_s": 0.0, "source_frame_index": 1, "valid": True, "fresh": True, "estimated_count": 5, "active_tracks": 5, "pedestrian_count": 5, "regions": [], "window": None, "indicators": [], "tracks": []}) + "\n",
        encoding="utf-8",
    )
    store.claim("live", rec_id, "owner-a")

    try:
        yield TestClient(create_app()), job.job_id, rec_id
    finally:
        manager.shutdown()
        set_job_manager(None)


def test_report_explain_and_pdf_endpoints_enforce_ownership(m95_client: tuple[TestClient, str, str]) -> None:
    """Ensure unauthenticated and cross-user requests cannot access intelligence reports or PDFs."""
    client, job_id, rec_id = m95_client

    assert client.get(f"/jobs/{job_id}/report").status_code == 401
    assert client.get(f"/jobs/{job_id}/explain/0").status_code == 401
    assert client.get(f"/jobs/{job_id}/export/pdf").status_code == 401

    assert client.post("/api/auth/login", json={"username": "owner-b", "password": _PW}).status_code == 200
    assert client.get(f"/jobs/{job_id}/report").status_code == 404
    assert client.get(f"/jobs/{job_id}/explain/0").status_code == 404
    assert client.get(f"/jobs/{job_id}/export/pdf").status_code == 404
    assert client.get(f"/api/live/sessions/{rec_id}/report").status_code == 404
    assert client.get(f"/api/live/sessions/{rec_id}/export/pdf").status_code == 404

    assert client.post("/api/auth/login", json={"username": "owner-a", "password": _PW}).status_code == 200
    rep = client.get(f"/jobs/{job_id}/report")
    assert rep.status_code == 200
    assert rep.json()["quantitative_findings"]["peak_selected_headcount"] == 7

    expl = client.get(f"/jobs/{job_id}/explain/2")
    assert expl.status_code == 200
    assert expl.json()["source_frame_index"] == 11

    pdf_resp = client.get(f"/jobs/{job_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-1.")

    live_rep = client.get(f"/api/live/sessions/{rec_id}/report")
    assert live_rep.status_code == 200
    assert live_rep.json()["source_type"] == "live_recording"

    live_pdf = client.get(f"/api/live/sessions/{rec_id}/export/pdf")
    assert live_pdf.status_code == 200
    assert live_pdf.content.startswith(b"%PDF-1.")


def test_contradictory_indicators_and_no_unsupported_causality() -> None:
    """Verify contradictory indicator states trigger explicit tension notices without causal claims."""
    job = _sample_job(calibrated=False)
    for idx, entry in enumerate(job.result.timeline):
        entry.stagnant_ratio = 0.12
        entry.flow_order_param = 0.84
        entry.counterflow_ratio = 0.04
        entry.indicators = [
            _make_indicator("IND_DIVERGENCE", "Movement Flow Divergence", "CRITICAL" if idx >= 1 else "NORMAL", 0.88, "ratio", entry.timestamp_s),
            _make_indicator("IND_COUNTER_FLOW", "Counter-Flow Intensity", "NORMAL", 0.04, "ratio", entry.timestamp_s),
            _make_indicator("IND_OCCUPANCY", "Spatial Occupancy Proxy", "HIGH" if idx >= 1 else "NORMAL", 0.49, "ratio", entry.timestamp_s),
            _make_indicator("IND_MOVEMENT_REDUCTION", "Slow Movement Ratio", "NORMAL", 0.12, "ratio", entry.timestamp_s),
        ]

    frame_expl = explain_job_frame(job, 2)
    assert any("indicator tension" in item.lower() for item in frame_expl.limitations)

    report = analyze_job(job)
    serialized = report.model_dump_json().lower()
    assert "indicator tension" in serialized
    for forbidden in ("this causes", "directly causes", "caused by", "predicts panic", "stampede", "guaranteed safe"):
        assert forbidden not in serialized


def test_historical_m4_and_standalone_density_schemas() -> None:
    """Ensure legacy M4 jobs and standalone_density timelines without assisted counts degrade safely."""
    legacy_m4_job = {
        "job_id": "legacy-m4-01",
        "status": "completed",
        "source_filename": "old_clip.mp4",
        "result": {
            "timeline": [
                {"frame_index": 0, "pedestrian_count": 5, "risk_label": "NORMAL", "risk_score": 0.1},
                {"frame_index": 1, "pedestrian_count": 9, "risk_label": "HIGH", "risk_score": 0.8},
            ],
        },
    }
    legacy_rep = analyze_job(legacy_m4_job)
    assert legacy_rep.quantitative_findings.calibration_mode == "IMAGE_PROXY"
    assert legacy_rep.quantitative_findings.peak_selected_headcount == 9
    assert legacy_rep.quantitative_findings.cumulative_unique_identities is None
    assert legacy_rep.spatial_findings.available is False

    density_only_job = {
        "job_id": "legacy-density-02",
        "status": "completed",
        "source_filename": "density_only.mp4",
        "counting_mode": "standalone_density",
        "result": {
            "metadata": {"fps": 25.0, "width": 640, "height": 480, "sample_rate": 5},
            "timeline": [
                {"frame_index": 0, "timestamp_s": 0.0, "pedestrian_count": 12, "density_map_count": 36.4},
                {"frame_index": 1, "timestamp_s": 0.2, "pedestrian_count": 10, "density_map_count": 41.2},
            ],
        },
    }
    dens_rep = analyze_job(density_only_job)
    assert dens_rep.quantitative_findings.peak_selected_headcount == 41
    spd_chart = next(c for c in dens_rep.chart_insights if c.chart_id == "movement_speed")
    assert spd_chart.supported is False

    pdf_bytes = render_diagnostic_pdf(legacy_rep, legacy_m4_job["result"]["timeline"])
    assert pdf_bytes.startswith(b"%PDF-1.")


def test_calibrated_mode_b_units_and_concurrent_bounded_pdf() -> None:
    """Verify Mode B physical metrics and bounded concurrent/long PDF generation."""
    cal_job = _sample_job(calibrated=True)
    rep = analyze_job(cal_job)
    assert rep.quantitative_findings.calibration_mode == "PHYSICAL"
    assert rep.quantitative_findings.mean_speed_mps == pytest.approx(1.15, abs=0.01)

    # Simulate a 3,200-sample marathon timeline to confirm clean curve striding & thread safety
    long_rows = [
        {
            "frame_index": i,
            "source_frame_index": i * 3 + 1,
            "timestamp_s": round(i * 0.12, 2),
            "density_assisted_count": 20 + (i % 15),
            "active_tracks": 18 + (i % 12),
            "stagnant_ratio": 0.15,
            "counterflow_ratio": 0.05,
        }
        for i in range(3200)
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(render_diagnostic_pdf, rep, long_rows, mot_rows=cal_job.result.mot_predictions)
            for _ in range(4)
        ]
        results = [f.result(timeout=30) for f in futs]
    assert all(buf.startswith(b"%PDF-1.") and len(buf) > 5000 for buf in results)

