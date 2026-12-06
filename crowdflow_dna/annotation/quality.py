"""Multi-annotator quality control, verification, and adjudication audit.

Provides verification logic across certified annotator sessions, conflict
detection, and expert adjudication logging adhering to the M3 Ground Truth Protocol.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from pydantic import BaseModel, ConfigDict, Field

from crowdflow_dna.annotation.agreement import (
    calculate_cohens_kappa,
    calculate_fleiss_kappa,
    calculate_percentage_agreement,
    detect_borderline_consensus,
)
from crowdflow_dna.annotation.schemas import (
    AnnotationSession,
    FlowStateClass,
    WindowAnnotation,
)


class AdjudicationDecision(BaseModel):
    """Formal adjudication ruling by an expert crowd dynamicist on a contested window."""

    model_config = ConfigDict(extra="ignore")

    window_id: str = Field(..., description="Unique window identifier")
    original_annotations: List[WindowAnnotation] = Field(
        ...,
        description="Original divergent annotator decisions",
    )
    adjudicated_class: FlowStateClass = Field(
        ...,
        description="Final adjudicated crowd flow state class",
    )
    adjudicator_id: str = Field(..., description="Certified Senior Adjudicator identifier")
    scientific_rationale: str = Field(
        ...,
        description="Observable kinematic/behavioral reasoning justifying the ruling",
    )
    verified_external_incident: bool = Field(
        default=False,
        description="Mandatory verification flag for Class 6 (Dangerous Compression)",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC adjudication timestamp",
    )


class AdjudicationLog(BaseModel):
    """Ledger recording all expert adjudications for a sequence or session."""

    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(..., description="Target session or sequence identifier")
    decisions: List[AdjudicationDecision] = Field(
        default_factory=list,
        description="Recorded adjudication decisions",
    )

    def add_decision(self, decision: AdjudicationDecision) -> None:
        """Append an adjudication decision."""
        self.decisions.append(decision)

    def get_decision(self, window_id: str) -> Optional[AdjudicationDecision]:
        """Look up adjudication decision by window ID."""
        for d in self.decisions:
            if d.window_id == window_id:
                return d
        return None

    def export_json(self, output_path: Union[str, Path]) -> None:
        """Save adjudication log to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))

    @classmethod
    def load_json(cls, file_path: Union[str, Path]) -> AdjudicationLog:
        """Load adjudication log from JSON."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.model_validate(data)


class MultiAnnotatorVerifier:
    """Verifier for multi-annotator consistency and adjudication management."""

    def __init__(self, target_kappa: float = 0.75) -> None:
        """Initialize verifier with target agreement threshold.

        Args:
            target_kappa: Quality target for Cohen's kappa (default 0.75).
        """
        self.target_kappa = target_kappa

    def group_by_window(
        self,
        sessions: List[AnnotationSession],
    ) -> Dict[str, List[WindowAnnotation]]:
        """Group window annotations across all sessions by window_id.

        Args:
            sessions: List of AnnotationSession objects.

        Returns:
            Dictionary mapping window_id to list of WindowAnnotation records.
        """
        windows_map: Dict[str, List[WindowAnnotation]] = defaultdict(list)
        for session in sessions:
            for annot in session.window_annotations:
                windows_map[annot.window_id].append(annot)
        return windows_map

    def find_conflicts(self, sessions: List[AnnotationSession]) -> List[str]:
        """Identify window IDs where annotators assigned divergent flow state classes.

        Args:
            sessions: List of annotator sessions.

        Returns:
            Sorted list of conflicted window IDs.
        """
        windows_map = self.group_by_window(sessions)
        conflicts: List[str] = []

        for window_id, annots in windows_map.items():
            if len(annots) > 1:
                unique_classes = {a.assigned_class for a in annots}
                if len(unique_classes) > 1:
                    conflicts.append(window_id)

        return sorted(conflicts)

    def verify_sessions(
        self,
        sessions: List[AnnotationSession],
    ) -> Dict[str, Any]:
        """Audit multi-annotator agreement and produce comprehensive quality report.

        Args:
            sessions: List of AnnotationSession instances to verify.

        Returns:
            Quality audit report containing agreement metrics, conflict rates, and gate status.

        Raises:
            ValueError: If fewer than 2 sessions are provided.
        """
        if len(sessions) < 2:
            raise ValueError(f"Multi-annotator verification requires >= 2 sessions, got {len(sessions)}.")

        windows_map = self.group_by_window(sessions)

        # Find intersecting windows present in all sessions
        session_annotators = [s.annotator_ids[0] if s.annotator_ids else f"rater_{i}" for i, s in enumerate(sessions)]
        window_ids_per_session = [{a.window_id for a in s.window_annotations} for s in sessions]
        common_window_ids = sorted(set.intersection(*window_ids_per_session))

        if not common_window_ids:
            raise ValueError("No common window IDs found across provided annotation sessions.")

        n_common = len(common_window_ids)
        ratings_matrix: List[List[int]] = []
        labels_by_rater: Dict[str, List[int]] = {r: [] for r in session_annotators}

        for w_id in common_window_ids:
            row_labels: List[int] = []
            for rater_idx, session in enumerate(sessions):
                rater_name = session_annotators[rater_idx]
                annot = next(a for a in session.window_annotations if a.window_id == w_id)
                row_labels.append(int(annot.assigned_class))
                labels_by_rater[rater_name].append(int(annot.assigned_class))
            ratings_matrix.append(row_labels)

        # Compute metrics
        pairwise_cohens_kappas: Dict[str, float] = {}
        pairwise_agreements: Dict[str, float] = {}

        for i in range(len(session_annotators)):
            for j in range(i + 1, len(session_annotators)):
                r1 = session_annotators[i]
                r2 = session_annotators[j]
                pair_key = f"{r1}_vs_{r2}"
                kappa = calculate_cohens_kappa(labels_by_rater[r1], labels_by_rater[r2], num_classes=7)
                pct = calculate_percentage_agreement(labels_by_rater[r1], labels_by_rater[r2])
                pairwise_cohens_kappas[pair_key] = round(kappa, 4)
                pairwise_agreements[pair_key] = round(pct, 4)

        fleiss_kappa_val: Optional[float] = None
        if len(sessions) >= 3:
            fleiss_kappa_val = round(calculate_fleiss_kappa(ratings_matrix, num_classes=7), 4)

        conflicts = self.find_conflicts(sessions)
        borderline = detect_borderline_consensus(
            {w_id: [a.assigned_class for a in windows_map[w_id]] for w_id in common_window_ids}
        )

        min_pairwise_kappa = min(pairwise_cohens_kappas.values()) if pairwise_cohens_kappas else 0.0
        passed_quality_gate = bool(min_pairwise_kappa >= self.target_kappa)

        return {
            "total_common_windows": n_common,
            "raters": session_annotators,
            "pairwise_cohens_kappa": pairwise_cohens_kappas,
            "pairwise_percentage_agreement": pairwise_agreements,
            "fleiss_kappa": fleiss_kappa_val,
            "conflict_count": len(conflicts),
            "conflict_rate": round(len(conflicts) / n_common, 4),
            "borderline_count": len(borderline),
            "target_kappa": self.target_kappa,
            "passed_quality_gate": passed_quality_gate,
        }

    def adjudicate_conflict(
        self,
        window_id: str,
        original_annotations: List[WindowAnnotation],
        adjudicated_class: FlowStateClass,
        adjudicator_id: str,
        scientific_rationale: str,
        verified_external_incident: bool = False,
    ) -> AdjudicationDecision:
        """Formally adjudicate a contested window and validate protocol compliance.

        Args:
            window_id: Contested window identifier.
            original_annotations: Annotations assigned by primary raters.
            adjudicated_class: FlowStateClass chosen by expert adjudicator.
            adjudicator_id: Identifier of Senior Crowd Dynamicist.
            scientific_rationale: Qualitative reasoning citing observable kinematics.
            verified_external_incident: True only if physical compression is corroborated.

        Returns:
            Validated AdjudicationDecision.

        Raises:
            ValueError: If Class 6 is assigned without external incident verification.
        """
        if (
            adjudicated_class == FlowStateClass.DANGEROUS_COMPRESSION
            and not verified_external_incident
        ):
            raise ValueError(
                "Violation of Ground Truth Protocol: Class 6 (Dangerous Compression) "
                "shall NEVER be assigned without verified external structural/incident records."
            )

        if not scientific_rationale.strip():
            raise ValueError("Scientific rationale is mandatory for expert adjudication.")

        return AdjudicationDecision(
            window_id=window_id,
            original_annotations=original_annotations,
            adjudicated_class=adjudicated_class,
            adjudicator_id=adjudicator_id,
            scientific_rationale=scientific_rationale,
            verified_external_incident=verified_external_incident,
        )

    def build_consensus_annotations(
        self,
        sessions: List[AnnotationSession],
        adjudication_log: Optional[AdjudicationLog] = None,
    ) -> List[WindowAnnotation]:
        """Synthesize resolved consensus WindowAnnotation dataset across sessions.

        For unanimous windows, adopts the consensus class with mean confidence.
        For conflicted windows, applies the binding AdjudicationDecision.

        Args:
            sessions: List of verified annotator sessions.
            adjudication_log: Log of expert adjudications for resolving conflicts.

        Returns:
            List of final consensus WindowAnnotation records.

        Raises:
            ValueError: If any conflicted window has not been adjudicated.
        """
        windows_map = self.group_by_window(sessions)
        consensus_list: List[WindowAnnotation] = []

        for window_id in sorted(windows_map.keys()):
            annots = windows_map[window_id]
            unique_classes = {a.assigned_class for a in annots}

            if len(unique_classes) == 1:
                # Unanimous agreement
                sample = annots[0]
                mean_conf = sum(a.confidence for a in annots) / len(annots)
                # Combine unique attributes
                all_attrs: Set[str] = set()
                for a in annots:
                    all_attrs.update(a.attributes)

                consensus_list.append(
                    WindowAnnotation(
                        window_id=sample.window_id,
                        sequence_id=sample.sequence_id,
                        start_frame=sample.start_frame,
                        end_frame=sample.end_frame,
                        annotator_id="consensus",
                        assigned_class=sample.assigned_class,
                        confidence=round(mean_conf, 4),
                        attributes=sorted(all_attrs),
                        notes="Unanimous multi-annotator agreement",
                    )
                )
            else:
                # Conflict requires adjudication
                if adjudication_log is None:
                    raise ValueError(
                        f"Window '{window_id}' is in conflict across raters but no adjudication log was provided."
                    )
                decision = adjudication_log.get_decision(window_id)
                if decision is None:
                    raise ValueError(
                        f"Unresolved conflict: Window '{window_id}' lacks an adjudication decision."
                    )

                sample = annots[0]
                all_attrs = set()
                for a in annots:
                    all_attrs.update(a.attributes)

                consensus_list.append(
                    WindowAnnotation(
                        window_id=sample.window_id,
                        sequence_id=sample.sequence_id,
                        start_frame=sample.start_frame,
                        end_frame=sample.end_frame,
                        annotator_id=f"adjudicated_{decision.adjudicator_id}",
                        assigned_class=decision.adjudicated_class,
                        confidence=1.0,
                        attributes=sorted(all_attrs),
                        notes=f"Adjudicated: {decision.scientific_rationale}",
                    )
                )

        return consensus_list
