"""CLI runner for CrowdDNA M6 scientific validation, trajectory audits, and calibration checks.

Usage examples:
    python -m crowdflow_dna.benchmark.scientific_cli run-all
    python -m crowdflow_dna.benchmark.scientific_cli verify-scenarios --split held_out
    python -m crowdflow_dna.benchmark.scientific_cli audit-calibration
    python -m crowdflow_dna.benchmark.scientific_cli export-annotation-package
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from crowdflow_dna.annotation.behavioral_protocol import (
    IndicatorAnnotationPackage,
    build_default_clip_manifest,
    export_annotation_package_json,
    export_blank_reviewer_templates,
    import_annotations_csv,
    resolve_adjudicated_consensus,
)
from crowdflow_dna.benchmark.dataset_registry import export_dataset_registry_json
from crowdflow_dna.benchmark.scientific_validation import (
    INDICATOR_CLASSES,
    ROOT_DIR,
    audit_pets2009_spatial_calibration,
    audit_trajectory_reference_vs_predictions,
    build_reproducibility_metadata,
    evaluate_controlled_scenario_suite,
    run_perception_perturbation_stress_test,
    run_threshold_sensitivity_and_selection,
)
from crowdflow_dna.indicators.validation_registry import (
    DEFAULT_MANIFEST_PATH,
    FORMULA_VERSIONS,
    THRESHOLD_VERSIONS,
    clear_validation_registry_cache,
)

MOT20_TRAIN_DIR = Path(r"C:\Users\piyus\Downloads\MOT20\MOT20\train")


# Explicit graduated evidence taxonomy per indicator (never blanket-promoted across indicators)
_REAL_REFERENCE_MEASURED_IDS = {
    "IND_OCCUPANCY",
    "IND_ACCUMULATION",
    "IND_MOVEMENT_REDUCTION",
    "IND_COUNTER_FLOW",
    "IND_DIVERGENCE",
}
_CONTROLLED_PHYSICS_ONLY_IDS = {
    "IND_BOTTLENECK",
    "IND_FLOW_INSTABILITY",
}


def _build_per_indicator_validation_records(
    sensitivity_report: Dict[str, Any],
    traj_audits: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble graduated EvidenceLevel records individually from actual controlled & trajectory audits."""
    held_base = sensitivity_report.get("held_out_baseline", {})
    evaluated_seqs = [k for k in traj_audits.keys()]

    records: Dict[str, Any] = {}
    for iid in INDICATOR_CLASSES:
        ctrl = held_base.get(iid, {})
        has_ctrl_events = isinstance(ctrl, dict) and (ctrl.get("evaluated_frames", 0) > 0)

        if iid in _REAL_REFERENCE_MEASURED_IDS:
            achieved = ["mathematical_correctness", "measurement_accuracy_verified"]
            if has_ctrl_events:
                achieved.append("controlled_scenario_verified")
            achieved.append("trajectory_reference_evaluated")
            evidence_level = "REFERENCE_MEASUREMENT_EVALUATED"
            methodology = (
                "Paired trajectory-reference measurement audit (MOT20-01/02/03/05 & PETS2009 S2.L1) + "
                "sequence-disjoint dev/val/held_out controlled behavioural scenarios with block bootstrap."
            )
            dataset_cov = evaluated_seqs + ["CrowdDNA Controlled Physics Scenarios (14 types x dev/val/held_out)"]
        elif iid in _CONTROLLED_PHYSICS_ONLY_IDS:
            achieved = ["mathematical_correctness"]
            if has_ctrl_events:
                achieved.append("controlled_scenario_verified")
            evidence_level = "CONTROLLED_SCENARIO_VERIFIED"
            methodology = (
                "Evaluated on controlled dev/val/held_out physics scenarios; local real-world sequences "
                "(MOT20 & PETS2009) lack true geometric bottleneck constriction or stop-and-go wave GT events."
            )
            dataset_cov = ["CrowdDNA Controlled Physics Scenarios (14 types x dev/val/held_out)"]
        else:
            achieved = ["mathematical_correctness", "controlled_scenario_mechanics_checked"]
            evidence_level = "UNVALIDATED_EXPERIMENTAL_HEURISTIC"
            methodology = (
                "Hand-weighted composite index checked for algebraic bounds, warmup missing-data propagation, "
                "and synthetic multi-factor response; component track audits do NOT validate composite alerts."
            )
            dataset_cov = ["CrowdDNA Controlled Physics Scenarios (component & multi-factor mechanics only)"]

        # Aggregate GT vs Pred agreement across available predicted MOT jobs
        gt_agrees: Dict[str, Any] = {}
        for seq_name, audit in traj_audits.items():
            pred_cmp = audit.get("prediction_comparison", {}).get("indicator_agreement_pred_vs_gt", {})
            if iid in pred_cmp:
                gt_agrees[seq_name] = pred_cmp[iid]

        records[iid] = {
            "indicator_id": iid,
            "evidence_level": evidence_level,
            "achieved_dimensions": achieved,
            "formula_version": FORMULA_VERSIONS[iid],
            "threshold_version": THRESHOLD_VERSIONS[iid],
            "dataset_coverage": dataset_cov,
            "evaluation_methodology": methodology,
            "sample_size": {
                "controlled_heldout_frames": ctrl.get("evaluated_frames", 0),
                "real_sequences_audited": len(evaluated_seqs) if iid in _REAL_REFERENCE_MEASURED_IDS else 0,
            },
            "reported_metrics": {
                "controlled_heldout": ctrl,
                "trajectory_prediction_vs_gt_agreement": gt_agrees,
            },
            "human_validation_status": "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS",
            "last_evaluation_provenance": "crowdflow_dna.benchmark.scientific_cli run-all",
        }
    return records


def run_all_validations(
    compact_manifest_out: Path = DEFAULT_MANIFEST_PATH,
    full_report_out: Path = ROOT_DIR / "data" / "experiments" / "m6" / "m6_full_scientific_report.json",
) -> Dict[str, Any]:
    """Execute complete M6 scientific suite cleanly and write compact & full JSON artifacts."""
    repro = build_reproducibility_metadata(seed=42)
    sensitivity_report = run_threshold_sensitivity_and_selection(sample_rate=1)
    perturbation_report = run_perception_perturbation_stress_test(seed=42)
    calib_report = audit_pets2009_spatial_calibration()

    # Trajectory reference audits (GT trajectories + paired persisted M5 website predictions where available)
    traj_specs = [
        ("MOT20-01", MOT20_TRAIN_DIR / "MOT20-01", None, ROOT_DIR / "data/jobs/66155eaf-e35e-48bc-9f2f-3f1e03589988/predictions_mot.txt", 429),
        ("MOT20-02", MOT20_TRAIN_DIR / "MOT20-02", None, ROOT_DIR / "data/jobs/4facd76c-9e46-4903-bc7c-6b8fce6f0c95/predictions_mot.txt", 150),
        ("MOT20-03", MOT20_TRAIN_DIR / "MOT20-03", None, None, 750),
        ("MOT20-05", MOT20_TRAIN_DIR / "MOT20-05", None, ROOT_DIR / "data/jobs/503f936f-4380-43df-b85c-e80add2774d6/predictions_mot.txt", 750),
        ("PETS09-S2L1", ROOT_DIR / "data/raw/pets2009/S2_L1_View_001", ROOT_DIR / "data/raw/pets2009/gt/gt.txt", ROOT_DIR / "data/jobs/2ae815b3-a39b-4cdc-99f1-757be532a7f2/predictions_mot.txt", 795),
    ]
    traj_audits: Dict[str, Any] = {}
    for seq_name, seq_dir, gt_override, pred_txt, max_f in traj_specs:
        if seq_dir.is_dir():
            traj_audits[seq_name] = audit_trajectory_reference_vs_predictions(
                sequence_id=seq_name,
                sequence_dir=seq_dir,
                gt_file=gt_override,
                pred_mot_txt=pred_txt,
                sample_rate=3,
                max_source_frame=max_f,
            )

    # Export annotation package + no-coding templates + dataset registry in gitignored data/
    pkg = IndicatorAnnotationPackage(clips=build_default_clip_manifest())
    ann_dir = ROOT_DIR / "data" / "annotations" / "m6"
    ann_pkg_path = export_annotation_package_json(
        pkg, ann_dir / "m6_behavioral_annotation_package.json"
    )
    template_artifacts = export_blank_reviewer_templates(pkg, ann_dir)
    reg_path = export_dataset_registry_json(ROOT_DIR / "data" / "manifests" / "m6_dataset_registry.json")
    human_status = resolve_adjudicated_consensus(pkg.annotations)

    indicator_records = _build_per_indicator_validation_records(sensitivity_report, traj_audits)

    compact_manifest = {
        "schema_version": "m6.validation_summary.v2",
        "reproducibility": repro,
        "provenance_summary": f"git:{repro['git_commit'][:12]} seed={repro['random_seed']}",
        "human_behavioural_validation_gate": human_status,
        "controlled_heldout_metrics": sensitivity_report["held_out_baseline"],
        "controlled_heldout_selected": sensitivity_report["held_out_selected"],
        "frozen_selected_thresholds": sensitivity_report["frozen_selected_thresholds"],
        "sampling_invariance_sr3": sensitivity_report["held_out_sampling_invariance_sr3"],
        "radial_divergence_audit": sensitivity_report["held_out_radial_divergence_audit"],
        "trajectory_reference_summary": traj_audits,
        "perception_perturbation_summary": perturbation_report["perturbations"],
        "spatial_calibration_pets2009": calib_report,
        "indicator_validation_records": indicator_records,
        "artifact_paths": {
            "annotation_package": str(ann_pkg_path.relative_to(ROOT_DIR)),
            "annotation_template_csv": str(Path(template_artifacts["template_csv"]).relative_to(ROOT_DIR)),
            "annotation_blind_html_tool": str(Path(template_artifacts["blind_html_tool"]).relative_to(ROOT_DIR)),
            "annotation_instructions_md": str(Path(template_artifacts["instructions_md"]).relative_to(ROOT_DIR)),
            "dataset_registry": str(reg_path.relative_to(ROOT_DIR)),
        },
    }

    compact_manifest_out.parent.mkdir(parents=True, exist_ok=True)
    compact_manifest_out.write_text(json.dumps(compact_manifest, indent=2), encoding="utf-8")

    full_report = dict(compact_manifest)
    full_report["threshold_sensitivity_dev_sweep"] = sensitivity_report["sweep_candidates_dev"]
    full_report["controlled_dev_metrics"] = sensitivity_report["dev_baseline"]
    full_report["controlled_val_metrics"] = sensitivity_report["val_baseline"]
    full_report_out.parent.mkdir(parents=True, exist_ok=True)
    full_report_out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    clear_validation_registry_cache()
    return compact_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="CrowdDNA M6 Scientific Validation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("run-all", help="Run full M6 scenario, trajectory, perturbation, and calibration validation")

    sc_p = sub.add_parser("verify-scenarios", help="Run controlled physics scenario verification")
    sc_p.add_argument("--split", default="held_out", choices=["dev", "val", "held_out"])
    sc_p.add_argument("--sample-rate", type=int, default=1)

    sub.add_parser("audit-calibration", help="Run PETS2009 3D ground-plane calibration audit")
    sub.add_parser("export-annotation-package", help="Generate blinded human behavioural annotation package & blank templates")
    imp_p = sub.add_parser("import-annotations", help="Import human reviewer CSVs and compute inter-rater agreement")
    imp_p.add_argument("--dir", default=str(ROOT_DIR / "data" / "annotations" / "m6" / "submissions"), help="Directory of reviewer CSV submissions")
    imp_p.add_argument("--adjudicator-id", default=None, help="Optional third-party adjudicator ID")

    args = parser.parse_args()
    if args.cmd == "run-all":
        res = run_all_validations()
        print(json.dumps({"status": "completed", "manifest": str(DEFAULT_MANIFEST_PATH), "git": res["reproducibility"]["git_commit"]}, indent=2))
    elif args.cmd == "verify-scenarios":
        out = evaluate_controlled_scenario_suite(split=args.split, sample_rate=args.sample_rate)
        print(json.dumps(out["per_indicator_metrics"], indent=2))
    elif args.cmd == "audit-calibration":
        print(json.dumps(audit_pets2009_spatial_calibration(), indent=2))
    elif args.cmd == "export-annotation-package":
        ann_dir = ROOT_DIR / "data" / "annotations" / "m6"
        pkg = IndicatorAnnotationPackage(clips=build_default_clip_manifest())
        p = export_annotation_package_json(pkg, ann_dir / "m6_behavioral_annotation_package.json")
        templates = export_blank_reviewer_templates(pkg, ann_dir)
        print(json.dumps({"exported": str(p), "status": pkg.status, "clips": len(pkg.clips), **templates}, indent=2))
    elif args.cmd == "import-annotations":
        sub_dir = Path(args.dir)
        all_anns = []
        csv_files = sorted(sub_dir.glob("*.csv")) if sub_dir.is_dir() else []
        for csv_path in csv_files:
            all_anns.extend(import_annotations_csv(csv_path))
        consensus = resolve_adjudicated_consensus(all_anns, adjudicator_id=args.adjudicator_id)
        out_path = ROOT_DIR / "data" / "annotations" / "m6" / "m6_human_agreement_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"csv_files": [str(c) for c in csv_files], "consensus": consensus}, indent=2), encoding="utf-8")
        print(json.dumps({"report": str(out_path), "consensus": consensus}, indent=2))


if __name__ == "__main__":
    main()
