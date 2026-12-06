"""Unit tests for the M3.1 annotator submission validator script and fail-closed manifest verification."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Sequence

from scripts.validate_annotation_submission import validate_submission_file


def _build_manifest(
    campaign_id: str = "M3_1_PILOT_PETS09_S2L1",
    dataset: str = "PETS 2009",
    sequence_id: str = "PETS09-S2L1",
    assigned_raters: Sequence[str] = ("RATER_01", "RATER_02"),
    num_windows: int = 30,
) -> dict:
    """Helper to build a valid assignment manifest payload with shared windows."""
    return {
        "campaign_id": campaign_id,
        "dataset": dataset,
        "sequence_id": sequence_id,
        "viewpoint": "View_001",
        "native_fps": 7.0,
        "total_windows": num_windows,
        "assigned_raters": list(assigned_raters),
        "windows": [
            {
                "window_id": f"PETS09-S2L1_F{i*10:06d}_F{i*10+9:06d}_W{i:04d}",
                "window_idx": i,
                "start_frame": i * 10,
                "end_frame": i * 10 + 9,
                "start_file": f"{i*10+1:06d}.jpg",
                "end_file": f"{i*10+10:06d}.jpg",
                "start_time_s": round((i * 10) / 7.0, 4),
                "end_time_s": round((i * 10 + 9) / 7.0, 4),
                "duration_s": 1.4286,
            }
            for i in range(num_windows)
        ],
    }


def _build_partitioned_manifest(
    campaign_id: str = "M3_1_PILOT_PETS09_S2L1",
    dataset: str = "PETS 2009",
    sequence_id: str = "PETS09-S2L1",
) -> dict:
    """Helper with partitioned assignments mapping: RATER_01 has W0-W14, RATER_02 has W15-W29."""
    return {
        "campaign_id": campaign_id,
        "dataset": dataset,
        "sequence_id": sequence_id,
        "viewpoint": "View_001",
        "native_fps": 7.0,
        "total_windows": 30,
        "assignments": {
            "RATER_01": [
                {
                    "window_id": f"PETS09-S2L1_F{i*10:06d}_F{i*10+9:06d}_W{i:04d}",
                    "window_idx": i,
                }
                for i in range(15)
            ],
            "RATER_02": [
                {
                    "window_id": f"PETS09-S2L1_F{i*10:06d}_F{i*10+9:06d}_W{i:04d}",
                    "window_idx": i,
                }
                for i in range(15, 30)
            ],
        },
    }


def _build_payload(
    rater_id: str = "RATER_01",
    num_records: int = 30,
    start_idx: int = 0,
    campaign_id: str = "M3_1_PILOT_PETS09_S2L1",
    dataset: str = "PETS 2009",
    sequence_id: str = "PETS09-S2L1",
) -> dict:
    """Helper to build a valid completed submission payload."""
    return {
        "campaign_id": campaign_id,
        "dataset": dataset,
        "sequence_id": sequence_id,
        "rater_id": rater_id,
        "submissions": [
            {
                "window_id": f"PETS09-S2L1_F{i*10:06d}_F{i*10+9:06d}_W{i:04d}",
                "sequence_id": sequence_id,
                "assigned_class": 0,
                "confidence": 0.95,
                "is_ambiguous": False,
                "behavioral_cues": ["free_walk"],
                "notes": None,
            }
            for i in range(start_idx, start_idx + num_records)
        ],
    }


# =========================================================================
# 1. Mandatory Manifest & Expected-Rater Enforcement Regression Tests
# =========================================================================


def test_completed_submission_without_manifest_fails() -> None:
    """Regression Test 1: Completed submission without --manifest must fail immediately."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        sub_path = Path(tmp_dir) / "sub_no_manifest.json"
        sub_path.write_text(json.dumps(_build_payload(rater_id="RATER_01")), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path,
            manifest_path=None,
            expected_rater_id="RATER_01",
            allow_blank=False,
        )
        assert success is False
        assert summary["error"] == "manifest_required"
        assert summary["is_valid"] is False
        assert any(
            "Completed submissions require an assignment manifest" in e
            for e in summary["errors"]
        )


def test_completed_submission_without_expected_rater_fails() -> None:
    """Regression Test 2: Completed submission without --expected-rater must fail immediately."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_no_expected_rater.json"

        man_path.write_text(json.dumps(_build_manifest()), encoding="utf-8")
        sub_path.write_text(json.dumps(_build_payload(rater_id="RATER_01")), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id=None,
            allow_blank=False,
        )
        assert success is False
        assert summary["error"] == "expected_rater_required"
        assert summary["is_valid"] is False
        assert any(
            "Completed submissions require an explicit expected rater identity" in e
            for e in summary["errors"]
        )


def test_valid_rater_01_submission_passes() -> None:
    """Regression Test 3: Valid RATER_01 submission passes with manifest and matching expected rater."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_rater_01.json"

        man_path.write_text(json.dumps(_build_manifest()), encoding="utf-8")
        sub_path.write_text(json.dumps(_build_payload(rater_id="RATER_01")), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id="RATER_01",
            allow_blank=False,
        )
        assert success is True
        assert summary["is_valid"] is True
        assert summary["is_completed_submission"] is True
        assert summary["rater_id"] == "RATER_01"
        assert summary["valid_records"] == 30
        assert summary["unpopulated"] == 0
        assert len(summary["errors"]) == 0


def test_valid_rater_02_submission_passes() -> None:
    """Regression Test 4: Valid RATER_02 submission passes with manifest and matching expected rater."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_rater_02.json"

        man_path.write_text(json.dumps(_build_manifest()), encoding="utf-8")
        sub_path.write_text(json.dumps(_build_payload(rater_id="RATER_02")), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id="RATER_02",
            allow_blank=False,
        )
        assert success is True
        assert summary["is_valid"] is True
        assert summary["is_completed_submission"] is True
        assert summary["rater_id"] == "RATER_02"
        assert summary["valid_records"] == 30
        assert summary["unpopulated"] == 0
        assert len(summary["errors"]) == 0


def test_rater_01_submission_validated_as_rater_02_fails() -> None:
    """Regression Test 5: RATER_01 submission validated as RATER_02 fails on rater identity mismatch."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_rater_01.json"

        man_path.write_text(json.dumps(_build_manifest()), encoding="utf-8")
        sub_path.write_text(json.dumps(_build_payload(rater_id="RATER_01")), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id="RATER_02",
            allow_blank=False,
        )
        assert success is False
        assert summary["is_valid"] is False
        assert any(
            "Mismatched rater ownership: expected 'RATER_02', found 'RATER_01'" in e
            for e in summary["errors"]
        )


def test_both_raters_must_match_exact_assigned_window_sets() -> None:
    """Regression Test 6: Both raters must match their exact assigned window sets, rejecting cross-rater windows."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "partitioned_manifest.json"
        man_path.write_text(json.dumps(_build_partitioned_manifest()), encoding="utf-8")

        # Case A: RATER_01 submits their exact assigned windows (W0..W14) -> PASSES
        sub_r1_valid = Path(tmp_dir) / "sub_r1_valid.json"
        sub_r1_valid.write_text(
            json.dumps(_build_payload(rater_id="RATER_01", num_records=15, start_idx=0)),
            encoding="utf-8",
        )
        s_r1, sum_r1 = validate_submission_file(
            sub_r1_valid, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert s_r1 is True
        assert sum_r1["is_valid"] is True

        # Case B: RATER_02 submits their exact assigned windows (W15..W29) -> PASSES
        sub_r2_valid = Path(tmp_dir) / "sub_r2_valid.json"
        sub_r2_valid.write_text(
            json.dumps(_build_payload(rater_id="RATER_02", num_records=15, start_idx=15)),
            encoding="utf-8",
        )
        s_r2, sum_r2 = validate_submission_file(
            sub_r2_valid, manifest_path=man_path, expected_rater_id="RATER_02"
        )
        assert s_r2 is True
        assert sum_r2["is_valid"] is True

        # Case C: RATER_01 submits windows belonging to RATER_02 (W15..W29) -> FAILS
        sub_r1_with_r2_wins = Path(tmp_dir) / "sub_r1_with_r2_wins.json"
        sub_r1_with_r2_wins.write_text(
            json.dumps(_build_payload(rater_id="RATER_01", num_records=15, start_idx=15)),
            encoding="utf-8",
        )
        s_r1_bad, sum_r1_bad = validate_submission_file(
            sub_r1_with_r2_wins, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert s_r1_bad is False
        assert any("Window is assigned to another rater ('RATER_02')" in e for e in sum_r1_bad["errors"])
        assert any("Missing 15 assigned window ID(s) from manifest" in e for e in sum_r1_bad["errors"])

        # Case D: RATER_01 submits 14 of 15 assigned windows (omits 1) -> FAILS
        sub_r1_incomplete = Path(tmp_dir) / "sub_r1_incomplete.json"
        sub_r1_incomplete.write_text(
            json.dumps(_build_payload(rater_id="RATER_01", num_records=14, start_idx=0)),
            encoding="utf-8",
        )
        s_r1_inc, sum_r1_inc = validate_submission_file(
            sub_r1_incomplete, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert s_r1_inc is False
        assert any("Missing 1 assigned window ID(s) from manifest" in e for e in sum_r1_inc["errors"])


def test_blank_templates_structurally_valid_only_with_allow_blank() -> None:
    """Regression Test 7: Blank templates remain structurally valid only when --allow-blank is active."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "template.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=30)), encoding="utf-8")

        blank_payload = {
            "campaign_id": "M3_1_PILOT_PETS09_S2L1",
            "dataset": "PETS 2009",
            "sequence_id": "PETS09-S2L1",
            "rater_id": "RATER_01",
            "submissions": [
                {
                    "window_id": f"PETS09-S2L1_F{i*10:06d}_F{i*10+9:06d}_W{i:04d}",
                    "assigned_class": None,
                    "confidence": None,
                }
                for i in range(30)
            ],
        }
        sub_path.write_text(json.dumps(blank_payload), encoding="utf-8")

        # In template mode with allow_blank=True: passes structural check
        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id="RATER_01",
            allow_blank=True,
        )
        assert success is True
        assert summary["is_valid"] is True
        assert summary["is_blank_template"] is True
        assert summary["is_completed_submission"] is False
        assert len(summary["errors"]) == 0


def test_blank_templates_cannot_enter_completed_submission_acceptance() -> None:
    """Regression Test 8: Blank templates cannot enter completed-submission acceptance (allow_blank=False)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "template.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=30)), encoding="utf-8")

        blank_payload = {
            "campaign_id": "M3_1_PILOT_PETS09_S2L1",
            "dataset": "PETS 2009",
            "sequence_id": "PETS09-S2L1",
            "rater_id": "RATER_01",
            "submissions": [
                {
                    "window_id": f"PETS09-S2L1_F{i*10:06d}_F{i*10+9:06d}_W{i:04d}",
                    "assigned_class": None,
                    "confidence": None,
                }
                for i in range(30)
            ],
        }
        sub_path.write_text(json.dumps(blank_payload), encoding="utf-8")

        # In completed submission mode (allow_blank=False): strictly rejected
        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id="RATER_01",
            allow_blank=False,
        )
        assert success is False
        assert summary["is_valid"] is False
        assert summary["is_completed_submission"] is False
        assert summary["unpopulated"] == 30
        assert any("Unpopulated blank template detected" in e for e in summary["errors"])


def test_populated_submission_rejected_in_allow_blank_mode() -> None:
    """Verify that a populated submission is rejected when --allow-blank is passed (mode mismatch)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_populated.json"

        man_path.write_text(json.dumps(_build_manifest()), encoding="utf-8")
        sub_path.write_text(json.dumps(_build_payload(rater_id="RATER_01")), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path,
            manifest_path=man_path,
            expected_rater_id="RATER_01",
            allow_blank=True,
        )
        assert success is False
        assert summary["is_valid"] is False
        assert any("Blank template mode (--allow-blank) requires all annotations to be unpopulated" in e for e in summary["errors"])


# =========================================================================
# 2. Window Assignment & Exact Manifest Set Comparison Tests
# =========================================================================


def test_missing_expected_window_from_manifest() -> None:
    """Verify rejection when submission omits an assigned window."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_missing_win.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=30)), encoding="utf-8")
        # Submission contains only 29 records (omits W0029)
        sub_path.write_text(json.dumps(_build_payload(num_records=29)), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert any("Missing 1 assigned window ID(s) from manifest" in e for e in summary["errors"])
        assert any("PETS09-S2L1_F000290_F000299_W0029" in e for e in summary["errors"])


def test_extra_unassigned_window_not_in_manifest() -> None:
    """Verify rejection when submission includes extra unassigned windows."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_extra.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=30)), encoding="utf-8")
        # Submission has 31 records (includes unassigned W0030)
        sub_path.write_text(json.dumps(_build_payload(num_records=31)), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert any("Found 1 unassigned or foreign window ID(s)" in e for e in summary["errors"])
        assert any("PETS09-S2L1_F000300_F000309_W0030" in e for e in summary["errors"])


def test_substituted_window_retaining_30_records() -> None:
    """Completion criterion: Reject submission containing 30 unique records if 1 is foreign."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_substituted.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=30)), encoding="utf-8")

        payload = _build_payload(num_records=30)
        # Substitute the last window with a foreign ID, retaining exactly 30 unique records
        foreign_id = "PETS09-S2L1_F999990_F999999_W9999"
        payload["submissions"][29]["window_id"] = foreign_id
        sub_path.write_text(json.dumps(payload), encoding="utf-8")

        # Verify uniqueness is preserved
        submitted_ids = [s["window_id"] for s in payload["submissions"]]
        assert len(submitted_ids) == len(set(submitted_ids)) == 30

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert any("Missing 1 assigned window ID(s) from manifest" in e for e in summary["errors"])
        assert any("PETS09-S2L1_F000290_F000299_W0029" in e for e in summary["errors"])
        assert any("Found 1 unassigned or foreign window ID(s)" in e for e in summary["errors"])
        assert any(foreign_id in e for e in summary["errors"])


def test_duplicate_window_ids() -> None:
    """Verify detection and rejection of duplicate window IDs."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_dup.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=5)), encoding="utf-8")
        payload = _build_payload(num_records=5)
        # Force a duplicate window_id
        payload["submissions"][1]["window_id"] = payload["submissions"][0]["window_id"]
        sub_path.write_text(json.dumps(payload), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        dup_errors = [e for e in summary["errors"] if "Duplicate window ID" in e]
        assert len(dup_errors) == 1


# =========================================================================
# 3. Rater Registration & Provenance Integrity Tests
# =========================================================================


def test_unregistered_rater_identity() -> None:
    """Verify rejection when submission rater identity is not registered in the manifest."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_unknown_rater.json"

        man_path.write_text(
            json.dumps(_build_manifest(assigned_raters=["RATER_01", "RATER_02"])),
            encoding="utf-8",
        )
        # Submission identifies as unregistered RATER_UNKNOWN
        sub_path.write_text(
            json.dumps(_build_payload(rater_id="RATER_UNKNOWN")),
            encoding="utf-8",
        )

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_UNKNOWN"
        )
        assert success is False
        assert any(
            "Expected rater 'RATER_UNKNOWN' is not registered in manifest assigned raters" in e
            for e in summary["errors"]
        )


def test_incorrect_dataset_or_assignment_provenance() -> None:
    """Verify rejection on campaign_id, dataset, or sequence_id mismatch."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_bad_provenance.json"

        man_path.write_text(
            json.dumps(_build_manifest(campaign_id="M3_1_PILOT", dataset="PETS 2009", sequence_id="S2L1")),
            encoding="utf-8",
        )
        # Submission has conflicting dataset and campaign
        sub_path.write_text(
            json.dumps(
                _build_payload(campaign_id="WRONG_CAMPAIGN", dataset="WRONG_DATASET", sequence_id="S2L1")
            ),
            encoding="utf-8",
        )

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert any("submission campaign 'WRONG_CAMPAIGN' does not match manifest" in e for e in summary["errors"])
        assert any("submission dataset 'WRONG_DATASET' does not match manifest" in e for e in summary["errors"])


def test_missing_or_malformed_manifest() -> None:
    """Verify safe failure when manifest is missing or malformed."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        sub_path = Path(tmp_dir) / "sub.json"
        sub_path.write_text(json.dumps(_build_payload()), encoding="utf-8")

        # Case A: Missing manifest path
        non_existent_manifest = Path(tmp_dir) / "non_existent.json"
        success_missing, summary_missing = validate_submission_file(
            sub_path, manifest_path=non_existent_manifest, expected_rater_id="RATER_01"
        )
        assert success_missing is False
        assert summary_missing["error"] == "manifest_not_found"

        # Case B: Malformed manifest JSON
        malformed_manifest = Path(tmp_dir) / "bad_manifest.json"
        malformed_manifest.write_text("{ unquoted_key: 1, }", encoding="utf-8")
        success_malformed, summary_malformed = validate_submission_file(
            sub_path, manifest_path=malformed_manifest, expected_rater_id="RATER_01"
        )
        assert success_malformed is False
        assert summary_malformed["error"] == "malformed_manifest"


# =========================================================================
# 4. Schema & Data Bounds Tests
# =========================================================================


def test_invalid_classes() -> None:
    """Verify rejection of out-of-range class labels."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_invalid_class.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=2)), encoding="utf-8")
        payload = _build_payload(num_records=2)
        # Class 6 (Dangerous Compression) is prohibited
        payload["submissions"][0]["assigned_class"] = 6
        payload["submissions"][1]["assigned_class"] = "invalid_string"
        sub_path.write_text(json.dumps(payload), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert len(summary["errors"]) == 2


def test_invalid_confidence() -> None:
    """Verify rejection of confidence values outside [0.0, 1.0]."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_conf.json"

        man_path.write_text(json.dumps(_build_manifest(num_windows=2)), encoding="utf-8")
        payload = _build_payload(num_records=2)
        payload["submissions"][0]["confidence"] = 1.5
        payload["submissions"][1]["confidence"] = -0.2
        sub_path.write_text(json.dumps(payload), encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert len(summary["errors"]) == 2


def test_malformed_json_submission() -> None:
    """Verify rejection of syntactically malformed submission JSON."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        man_path = Path(tmp_dir) / "manifest.json"
        sub_path = Path(tmp_dir) / "sub_malformed.json"

        man_path.write_text(json.dumps(_build_manifest()), encoding="utf-8")
        sub_path.write_text("{ unquoted_key: 123, }", encoding="utf-8")

        success, summary = validate_submission_file(
            sub_path, manifest_path=man_path, expected_rater_id="RATER_01"
        )
        assert success is False
        assert summary["error"] == "malformed_json"
