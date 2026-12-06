"""Validate an annotator submission file against the M3.1 Pilot schema and assignment manifest.

Usage:
    # Validate completed submission for RATER_01 (requires --manifest and --expected-rater)
    python scripts/validate_annotation_submission.py data/annotations/raters/rater_01/submission_RATER_01.json --manifest data/annotations/pilot_assignment_manifest.json --expected-rater RATER_01

    # Validate completed submission for RATER_02
    python scripts/validate_annotation_submission.py data/annotations/raters/rater_02/submission_RATER_02.json --manifest data/annotations/pilot_assignment_manifest.json --expected-rater RATER_02

    # Verify blank template integrity against manifest
    python scripts/validate_annotation_submission.py data/annotations/submission_template_RATER_01.json --manifest data/annotations/pilot_assignment_manifest.json --allow-blank
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import json  # noqa: E402
from typing import Any, Dict, List, Optional, Set, Tuple, Union  # noqa: E402

from pydantic import ValidationError  # noqa: E402

from crowdflow_dna.annotation.workflow import PilotAnnotation, PilotFlowClass  # noqa: E402


def validate_submission_file(
    file_path: Union[str, Path],
    manifest_path: Optional[Union[str, Path]] = None,
    expected_rater_id: Optional[str] = None,
    allow_blank: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Validate completeness, schema adherence, and assignment manifest conformance.

    Fail-Closed Validation Policy:
    1. Completed submissions (allow_blank=False) REQUIRE both an explicit assignment manifest
       (--manifest) and an explicit expected rater identity (--expected-rater).
       Silent fallback to schema-only validation is strictly prohibited.
    2. File existence and JSON parse integrity (rejects malformed JSON).
    3. Manifest validation:
       - Manifest file existence and JSON parse integrity (fails safely on missing/malformed manifest).
       - Consistent assignment structure ('assigned_raters' or 'assignments').
       - Registration of expected rater and submission rater in the manifest.
       - Exact set comparison: submitted window IDs must match assigned window IDs for that rater.
       - Rejection of missing, extra, unassigned, or foreign window IDs.
       - Explicit rejection of windows assigned to another rater.
       - Provenance verification: campaign_id / dataset / sequence_id matching.
    4. Top-level and record-level 'rater_id' consistency and ownership match.
    5. Uniqueness of window identifiers (rejects duplicate window IDs).
    6. Schema bounds: valid FlowStateClass (0-4), confidence in [0.0, 1.0].
    7. Blank-template vs completed submission status handling.

    Args:
        file_path: Path to the rater submission JSON file.
        manifest_path: Path to the assignment manifest JSON file. Required if allow_blank=False.
        expected_rater_id: Rater ID to enforce matching ownership. Required if allow_blank=False.
        allow_blank: If True, permits unpopulated fields for structural template verification.

    Returns:
        Tuple of (success: bool, summary: Dict[str, Any]).
    """
    path = Path(file_path)
    if not path.is_file():
        print(f"[ERROR] Submission file not found: {path}")
        return False, {
            "error": "file_not_found",
            "errors": [f"Submission file not found: {path}"],
            "is_valid": False,
        }

    # Fail-closed policy for completed submissions: mandatory manifest and expected rater
    if not allow_blank:
        if manifest_path is None:
            print(
                "[FAIL] Completed submissions require an assignment manifest (--manifest). "
                "Schema-only validation is prohibited."
            )
            return False, {
                "error": "manifest_required",
                "errors": [
                    "Completed submissions require an assignment manifest (--manifest). "
                    "Schema-only validation is prohibited."
                ],
                "is_valid": False,
            }
        if not expected_rater_id or not str(expected_rater_id).strip():
            print(
                "[FAIL] Completed submissions require an explicit expected rater identity (--expected-rater)."
            )
            return False, {
                "error": "expected_rater_required",
                "errors": [
                    "Completed submissions require an explicit expected rater identity (--expected-rater)."
                ],
                "is_valid": False,
            }

    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            print(f"[ERROR] Malformed JSON syntax in submission: {exc}")
            return False, {
                "error": "malformed_json",
                "details": str(exc),
                "errors": [f"Malformed JSON: {exc}"],
                "is_valid": False,
            }

    if not isinstance(data, dict):
        print("[ERROR] Root JSON structure must be an object/dict.")
        return False, {
            "error": "invalid_root_type",
            "errors": ["Root JSON structure must be an object/dict."],
            "is_valid": False,
        }

    campaign_id = data.get("campaign_id") or data.get("assignment_id")
    rater_id = data.get("rater_id")
    submissions = data.get("submissions")

    print(f"=== Validating Submission: {path.name} ===")
    print(f"Campaign ID:    {campaign_id}")
    print(f"Rater ID:       {rater_id}")
    if expected_rater_id:
        print(f"Expected Rater: {expected_rater_id}")

    errors: List[str] = []

    # 1. Rater ownership validation
    clean_expected_rater = expected_rater_id.strip() if expected_rater_id else None
    clean_rater = rater_id.strip() if (rater_id and isinstance(rater_id, str)) else None

    if not clean_rater:
        errors.append("Missing or empty required top-level 'rater_id'.")
    elif clean_expected_rater and clean_rater != clean_expected_rater:
        errors.append(
            f"Mismatched rater ownership: expected '{clean_expected_rater}', found '{clean_rater}'"
        )

    # 2. Submissions list validation
    if not isinstance(submissions, list) or len(submissions) == 0:
        errors.append("Missing, empty, or non-list 'submissions' payload.")
        print(f"[FAIL] {len(errors)} error(s) detected during header validation.")
        return False, {"error": "empty_submissions", "errors": errors, "is_valid": False}

    print(f"Records:        {len(submissions)}")

    # 3. Exact Manifest Validation (if manifest_path provided)
    expected_window_ids: Optional[Set[str]] = None
    other_raters_windows: Dict[str, str] = {}

    if manifest_path is not None:
        m_path = Path(manifest_path)
        if not m_path.is_file():
            print(f"[ERROR] Assignment manifest file not found: {m_path}")
            return False, {
                "error": "manifest_not_found",
                "errors": [f"Assignment manifest file not found: {m_path}"],
                "is_valid": False,
            }

        with open(m_path, "r", encoding="utf-8") as mf:
            try:
                manifest_data = json.load(mf)
            except json.JSONDecodeError as m_exc:
                print(f"[ERROR] Malformed manifest JSON syntax: {m_exc}")
                return False, {
                    "error": "malformed_manifest",
                    "details": str(m_exc),
                    "errors": [f"Malformed manifest JSON: {m_exc}"],
                    "is_valid": False,
                }

        if not isinstance(manifest_data, dict):
            print("[ERROR] Manifest root must be a JSON object/dict.")
            return False, {
                "error": "invalid_manifest_root",
                "errors": ["Manifest root must be a JSON object/dict."],
                "is_valid": False,
            }

        print(f"Manifest:       {m_path.name}")

        # Provenance verification
        man_campaign = manifest_data.get("campaign_id") or manifest_data.get("assignment_id")
        if campaign_id and man_campaign and campaign_id != man_campaign:
            errors.append(
                f"Provenance mismatch: submission campaign '{campaign_id}' does not match manifest '{man_campaign}'."
            )

        sub_dataset = data.get("dataset") or data.get("dataset_id")
        man_dataset = manifest_data.get("dataset") or manifest_data.get("dataset_id")
        if sub_dataset and man_dataset and sub_dataset != man_dataset:
            errors.append(
                f"Provenance mismatch: submission dataset '{sub_dataset}' does not match manifest '{man_dataset}'."
            )

        sub_seq = data.get("sequence_id")
        man_seq = manifest_data.get("sequence_id")
        if sub_seq and man_seq and sub_seq != man_seq:
            errors.append(
                f"Provenance mismatch: submission sequence_id '{sub_seq}' does not match manifest '{man_seq}'."
            )

        # Rater assignment verification within manifest
        assignments_map = manifest_data.get("assignments")
        assigned_raters_list = manifest_data.get("assigned_raters")

        registered_raters: Set[str] = set()
        if isinstance(assignments_map, dict):
            registered_raters.update(assignments_map.keys())
        if isinstance(assigned_raters_list, list):
            registered_raters.update(assigned_raters_list)

        # Verify expected rater is registered in manifest
        if clean_expected_rater and clean_expected_rater not in registered_raters:
            errors.append(
                f"Expected rater '{clean_expected_rater}' is not registered in manifest assigned raters: {sorted(list(registered_raters))}"
            )

        # Verify submission rater is registered in manifest
        if clean_rater and clean_rater not in registered_raters:
            errors.append(
                f"Rater '{clean_rater}' is not in manifest assigned_raters: {sorted(list(registered_raters))}"
            )

        # Determine expected window IDs for this rater
        active_rater = clean_expected_rater or clean_rater
        if isinstance(assignments_map, dict):
            if active_rater and active_rater in assignments_map:
                raw_wins = assignments_map[active_rater]
                if not isinstance(raw_wins, list):
                    errors.append(f"Inconsistent manifest: assignments for '{active_rater}' must be a list.")
                else:
                    expected_window_ids = {
                        w["window_id"] if isinstance(w, dict) else str(w)
                        for w in raw_wins
                    }
            for other_r, r_wins in assignments_map.items():
                if other_r != active_rater and isinstance(r_wins, list):
                    for w in r_wins:
                        w_id = w["window_id"] if isinstance(w, dict) else str(w)
                        other_raters_windows[w_id] = other_r
        elif isinstance(assigned_raters_list, list):
            raw_wins = manifest_data.get("windows")
            if not isinstance(raw_wins, list):
                errors.append("Inconsistent manifest: 'windows' must be a list of window records.")
            else:
                expected_window_ids = {
                    w["window_id"] if isinstance(w, dict) else str(w)
                    for w in raw_wins
                }
        else:
            errors.append(
                "Inconsistent manifest structure: manifest must define 'assigned_raters' list or 'assignments' dictionary."
            )

    seen_window_ids: Set[str] = set()
    submitted_window_ids: List[str] = []
    class_distribution = {c.name: 0 for c in PilotFlowClass}
    unpopulated = 0

    for idx, item in enumerate(submissions):
        if not isinstance(item, dict):
            errors.append(f"Record {idx}: Entry must be a dictionary object.")
            continue

        w_id = item.get("window_id", f"Record_{idx}")
        submitted_window_ids.append(w_id)

        # Check duplicate window ID
        if w_id in seen_window_ids:
            errors.append(f"Window {w_id}: Duplicate window ID found in submission.")
        seen_window_ids.add(w_id)

        # Check record-level rater ownership if present
        item_rater = item.get("rater_id")
        if item_rater and clean_rater and item_rater.strip() != clean_rater:
            errors.append(
                f"Window {w_id}: Entry rater_id '{item_rater}' contradicts top-level rater_id '{clean_rater}'."
            )

        # Check if window is assigned to another rater in partitioned assignments
        if w_id in other_raters_windows:
            errors.append(
                f"Window {w_id}: Window is assigned to another rater ('{other_raters_windows[w_id]}') in manifest assignments."
            )

        assigned = item.get("assigned_class")
        conf = item.get("confidence")

        # Check unpopulated / template state
        if assigned is None or conf is None:
            unpopulated += 1
            if not allow_blank:
                errors.append(f"Window {w_id}: Unpopulated annotation (class={assigned}, conf={conf})")
            continue

        try:
            # Validate assigned_class integer & PilotFlowClass enum membership
            class_int = int(assigned)
            flow_class = PilotFlowClass(class_int)
        except (ValueError, TypeError):
            errors.append(
                f"Window {w_id}: Invalid assigned_class '{assigned}'. Must be integer in 0..4."
            )
            continue

        try:
            # Construct and validate PilotAnnotation
            annot = PilotAnnotation(
                window_id=w_id,
                sequence_id=item.get("sequence_id", "PETS09-S2L1"),
                rater_id=clean_rater if clean_rater else "UNKNOWN",
                assigned_class=flow_class,
                confidence=float(conf),
                is_ambiguous=bool(item.get("is_ambiguous", False)),
                behavioral_cues=item.get("behavioral_cues", []),
                notes=item.get("notes"),
            )
            class_distribution[annot.assigned_class.name] += 1
        except (ValueError, ValidationError, TypeError) as e:
            errors.append(f"Window {w_id}: Schema validation error: {e}")

    # Set comparison against manifest expected window IDs
    if expected_window_ids is not None:
        submitted_set = set(submitted_window_ids)
        missing_from_submission = expected_window_ids - submitted_set
        extra_in_submission = submitted_set - expected_window_ids

        if missing_from_submission:
            errors.append(
                f"Missing {len(missing_from_submission)} assigned window ID(s) from manifest: "
                f"{sorted(list(missing_from_submission))}"
            )
        if extra_in_submission:
            errors.append(
                f"Found {len(extra_in_submission)} unassigned or foreign window ID(s) not in manifest: "
                f"{sorted(list(extra_in_submission))}"
            )

    is_blank = (unpopulated == len(submissions) and len(submissions) > 0)

    summary: Dict[str, Any] = {
        "file": str(path),
        "manifest": str(manifest_path) if manifest_path else None,
        "campaign_id": campaign_id,
        "rater_id": clean_rater,
        "expected_rater_id": clean_expected_rater,
        "mode": "template_validation" if allow_blank else "completed_submission",
        "total_records": len(submissions),
        "valid_records": len(submissions) - len(errors),
        "unpopulated": unpopulated,
        "is_blank_template": is_blank,
        "is_completed_submission": False,
        "errors": errors,
        "class_distribution": class_distribution,
    }

    print("\n--- Validation Summary ---")
    print(f"Validation mode: {summary['mode']}")
    print(f"Valid records:   {summary['valid_records']}")
    print(f"Errors / Issues: {len(errors)}")
    print(f"Unpopulated:     {unpopulated}")

    if is_blank:
        if allow_blank:
            print("\n[INFO] Valid blank template detected (--allow-blank active). Structure is sound.")
            summary["is_valid"] = len(errors) == 0
            if summary["is_valid"]:
                return True, summary
        else:
            errors.append(
                "Unpopulated blank template detected. Completed submissions require "
                "all windows to be labeled. (Use --allow-blank to verify template syntax)."
            )
    elif allow_blank:
        errors.append(
            f"Partially or fully populated submission detected ({len(submissions) - unpopulated}/{len(submissions)} labeled). "
            "Blank template mode (--allow-blank) requires all annotations to be unpopulated."
        )

    print("\nAssigned Class Distribution:")
    for cls_name, count in class_distribution.items():
        print(f"  {cls_name:25s}: {count}")

    if errors:
        print(f"\n[FAIL] {len(errors)} error(s) detected:")
        for err in errors[:10]:
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more.")
        summary["is_valid"] = False
        summary["is_completed_submission"] = False
        return False, summary

    print("\n[SUCCESS] Submission file is 100% valid and ready for ingestion.")
    summary["is_valid"] = True
    summary["is_completed_submission"] = not allow_blank
    return True, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate an annotator submission JSON file against schema and assignment manifest."
    )
    parser.add_argument("file", type=Path, help="Path to submission JSON file")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to assignment manifest JSON file (required for completed submissions)",
    )
    parser.add_argument(
        "--expected-rater",
        type=str,
        default=None,
        help="Enforce expected rater ID (e.g. 'RATER_01'; required for completed submissions)",
    )
    parser.add_argument(
        "--allow-blank",
        action="store_true",
        help="Allow unpopulated entries if checking blank template integrity",
    )
    args = parser.parse_args()

    success, _ = validate_submission_file(
        args.file,
        manifest_path=args.manifest,
        expected_rater_id=args.expected_rater,
        allow_blank=args.allow_blank,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
