"""Milestone M3.1 — Executable Annotation Workflow Subsystem.

Provides end-to-end tooling for pre-pilot and pilot annotation campaigns:
- Deterministic temporal window extraction and stable identifier generation.
- Streamlined 4-class operational crowd flow taxonomy (Classes 0-3).
- Multi-rater assignment management (supporting 1, 2, or 3 independent raters).
- Strict annotator isolation and revision tracking.
- Borderline / ambiguity flag recording.
- Expert adjudication ledger.
- Export integrity verification and schema validation.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from enum import IntEnum
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from crowdflow_dna.annotation.agreement import (
    calculate_cohens_kappa,
    calculate_fleiss_kappa,
    calculate_percentage_agreement,
)
from crowdflow_dna.annotation.schemas import FlowStateClass


class PilotFlowClass(IntEnum):
    """Five-state operational taxonomy for real-world video crowd analysis.

    Classes 0-3 represent observable behavioral crowd regimes, while Class 4
    provides an explicit mechanism for ambiguous or unclassifiable windows:
    - FREE_FLOW (0): Free walking, uninhibited passing, open personal space (> 2 arm lengths / > 2.0m).
    - IMPEDED_FLOW (1): Platooning, lane-locking, passing requires steering around others (~1 arm length / 1.0-2.0m).
    - DENSE_CONSTRAINED_FLOW (2): Shuffle gait, involuntary pace matching, close packing (< 1 arm length / < 1.0m).
    - STAGNANT_QUEUE_BOTTLENECK (3): Arrested forward movement, stationary waiting lines (v near zero).
    - UNCLASSIFIABLE (4): Severe occlusion, camera glare, scene transition, or insufficient visual evidence.
    """

    FREE_FLOW = 0
    IMPEDED_FLOW = 1
    DENSE_CONSTRAINED_FLOW = 2
    STAGNANT_QUEUE_BOTTLENECK = 3
    UNCLASSIFIABLE = 4

    def to_3class(self) -> int:
        """Maps 4 operational states into canonical 3-class macro baseline regime.

        Returns:
            0: Safe (FREE_FLOW)
            1: Congesting (IMPEDED_FLOW)
            2: Severe Gridlock / Breakdown (DENSE_CONSTRAINED_FLOW, STAGNANT_QUEUE_BOTTLENECK)
           -1: Unclassifiable / Excluded from supervised training (UNCLASSIFIABLE)
        """
        val = int(self)
        if val == 0:
            return 0
        elif val == 1:
            return 1
        elif val in (2, 3):
            return 2
        elif val == 4:
            return -1
        raise ValueError(f"Invalid PilotFlowClass value: {self}")

    @classmethod
    def from_7class(cls, class_7: Union[int, FlowStateClass]) -> PilotFlowClass:
        """Maps a 7-class FlowStateClass into the 4-class pilot taxonomy.

        Args:
            class_7: 7-class index or enum.

        Returns:
            PilotFlowClass enum member.

        Raises:
            ValueError: If input is Class 6 (Dangerous Compression), which cannot
                be inferred from surveillance video alone.
        """
        val = int(class_7)
        if val in (0, 1):
            return cls.FREE_FLOW
        elif val == 2:
            return cls.IMPEDED_FLOW
        elif val in (3, 4):
            return cls.DENSE_CONSTRAINED_FLOW
        elif val == 5:
            return cls.STAGNANT_QUEUE_BOTTLENECK
        elif val == 6:
            raise ValueError(
                "Class 6 (Dangerous Compression) cannot be inferred from surveillance video "
                "without independent external incident casualty records."
            )
        raise ValueError(f"Unknown 7-class value: {class_7}")


class TemporalWindow(BaseModel):
    """Immutable metadata representing an extracted temporal sliding window."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    window_id: str = Field(..., description="Stable deterministic window identifier")
    sequence_id: str = Field(..., description="Source video sequence identifier")
    window_idx: int = Field(..., ge=0, description="Sequential window index within sequence")
    start_frame: int = Field(..., ge=0, description="Zero-based inclusive starting frame")
    end_frame: int = Field(..., ge=0, description="Zero-based inclusive ending frame")
    start_time_s: float = Field(..., ge=0.0, description="Start timestamp in seconds")
    end_time_s: float = Field(..., ge=0.0, description="End timestamp in seconds")
    fps: float = Field(..., gt=0.0, description="Video framerate in frames per second")
    camera_id: Optional[str] = Field(default=None, description="Camera viewpoint identifier")
    duration_s: float = Field(..., gt=0.0, description="Temporal duration in seconds")

    @field_validator("end_frame")
    @classmethod
    def validate_frames(cls, v: int, info: Any) -> int:
        """Ensure end_frame is greater than or equal to start_frame."""
        start = info.data.get("start_frame")
        if start is not None and v < start:
            raise ValueError(f"end_frame ({v}) cannot be less than start_frame ({start})")
        return v


def generate_window_id(
    sequence_id: str,
    start_frame: int,
    end_frame: int,
    window_idx: int,
) -> str:
    """Generate a human-readable, deterministic, unique window identifier.

    Format: ``{sequence_id}_F{start:06d}_F{end:06d}_W{idx:04d}``

    Example: ``PETS2009-S2L1_F000000_F000009_W0000``
    """
    clean_seq = sequence_id.strip().replace(" ", "_")
    return f"{clean_seq}_F{start_frame:06d}_F{end_frame:06d}_W{window_idx:04d}"


class WindowExtractor:
    """Slices video sequences into deterministic, reproducible temporal windows."""

    def __init__(
        self,
        window_size_frames: int = 10,
        stride_frames: int = 10,
    ) -> None:
        """Initialize window extractor with frame interval parameters.

        Args:
            window_size_frames: Number of consecutive frames per window (default 10 = 1.0s at 10 fps).
            stride_frames: Step size between consecutive window starts (default 10 = non-overlapping).
        """
        if window_size_frames < 1:
            raise ValueError(f"window_size_frames must be >= 1, got {window_size_frames}")
        if stride_frames < 1:
            raise ValueError(f"stride_frames must be >= 1, got {stride_frames}")

        self.window_size_frames = window_size_frames
        self.stride_frames = stride_frames

    def extract_windows(
        self,
        sequence_id: str,
        total_frames: int,
        fps: float,
        camera_id: Optional[str] = None,
        max_windows: Optional[int] = None,
    ) -> List[TemporalWindow]:
        """Extract temporal windows across a video sequence.

        Args:
            sequence_id: Unique sequence identifier.
            total_frames: Total number of frames in the sequence.
            fps: Video frames per second.
            camera_id: Optional camera identifier.
            max_windows: Optional upper bound on number of windows extracted.

        Returns:
            List of ordered TemporalWindow instances.
        """
        if total_frames < self.window_size_frames:
            return []
        if fps <= 0.0:
            raise ValueError(f"fps must be strictly positive, got {fps}")

        windows: List[TemporalWindow] = []
        w_idx = 0
        start = 0

        while start + self.window_size_frames <= total_frames:
            end = start + self.window_size_frames - 1
            start_t = round(start / fps, 4)
            end_t = round(end / fps, 4)
            dur = round((end - start + 1) / fps, 4)

            w_id = generate_window_id(sequence_id, start, end, w_idx)
            w = TemporalWindow(
                window_id=w_id,
                sequence_id=sequence_id,
                window_idx=w_idx,
                start_frame=start,
                end_frame=end,
                start_time_s=start_t,
                end_time_s=end_t,
                fps=fps,
                camera_id=camera_id,
                duration_s=dur,
            )
            windows.append(w)
            w_idx += 1

            if max_windows is not None and len(windows) >= max_windows:
                break

            start += self.stride_frames

        return windows


class PilotAnnotation(BaseModel):
    """Individual human annotation record for a temporal window."""

    model_config = ConfigDict(extra="ignore")

    window_id: str = Field(..., description="Target window identifier")
    sequence_id: str = Field(..., description="Target sequence identifier")
    rater_id: str = Field(..., description="Identifier of the annotator (e.g. 'RATER_A')")
    assigned_class: PilotFlowClass = Field(
        ...,
        description="Assigned 4-class crowd state (0: Free, 1: Impeded, 2: Dense, 3: Stagnant)",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Rater certainty score in [0.0, 1.0]",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="Flag indicating difficult or borderline visual interpretation",
    )
    behavioral_cues: List[str] = Field(
        default_factory=list,
        description="Observed behavioral tags (e.g. ['lane_formation', 'shuffle_gait', 'queue'])",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Qualitative annotator notes",
    )
    revision: int = Field(default=1, ge=1, description="Annotation revision version")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC annotation timestamp",
    )


class PilotAdjudicationDecision(BaseModel):
    """Binding adjudication decision by an expert resolving split rater opinions."""

    model_config = ConfigDict(extra="ignore")

    window_id: str = Field(..., description="Target window identifier")
    adjudicator_id: str = Field(..., description="Senior adjudicator identifier")
    original_annotations: List[PilotAnnotation] = Field(
        ...,
        description="Pre-adjudication discordant annotations from all raters",
    )
    adjudicated_class: PilotFlowClass = Field(
        ...,
        description="Final binding class decision",
    )
    scientific_rationale: str = Field(
        ...,
        description="Kinematic justification for the ruling",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC adjudication timestamp",
    )


class AnnotatorAssignmentManager:
    """Manages window distribution across 1, 2, or 3 independent raters."""

    def __init__(self, registered_raters: Optional[Sequence[str]] = None) -> None:
        """Initialize assignment manager with registered rater pool."""
        self.raters: List[str] = list(registered_raters) if registered_raters else []
        self._annotations: Dict[str, Dict[str, PilotAnnotation]] = defaultdict(dict)
        self._adjudications: Dict[str, PilotAdjudicationDecision] = {}

    def register_rater(self, rater_id: str) -> None:
        """Register a new certified rater."""
        cleaned = rater_id.strip()
        if not cleaned:
            raise ValueError("Rater ID cannot be empty.")
        if cleaned not in self.raters:
            self.raters.append(cleaned)

    def assign_windows(
        self,
        windows: Sequence[TemporalWindow],
        target_raters: Optional[Sequence[str]] = None,
    ) -> Dict[str, List[str]]:
        """Assign windows to raters.

        Args:
            windows: Sequence of TemporalWindow instances.
            target_raters: Optional subset of raters. Defaults to all registered raters.

        Returns:
            Dict mapping rater_id to list of assigned window_ids.
        """
        raters_to_use = list(target_raters) if target_raters else self.raters
        if not raters_to_use:
            raise ValueError("No raters available for assignment.")

        assignments: Dict[str, List[str]] = {r: [] for r in raters_to_use}
        for w in windows:
            for r in raters_to_use:
                assignments[r].append(w.window_id)

        return assignments

    def submit_annotation(self, annotation: PilotAnnotation) -> None:
        """Record an annotation from a rater, preserving rater isolation."""
        w_id = annotation.window_id
        r_id = annotation.rater_id

        # Update revision if already present
        if r_id in self._annotations[w_id]:
            prev = self._annotations[w_id][r_id]
            annotation.revision = prev.revision + 1

        self._annotations[w_id][r_id] = annotation

    def get_annotations_for_window(self, window_id: str) -> List[PilotAnnotation]:
        """Retrieve all rater annotations for a specific window."""
        return list(self._annotations.get(window_id, {}).values())

    def get_submission_counts(self) -> Dict[str, int]:
        """Return total submissions per rater."""
        counts: Dict[str, int] = defaultdict(int)
        for w_dict in self._annotations.values():
            for r_id in w_dict.keys():
                counts[r_id] += 1
        return dict(counts)

    def find_conflicts(self, min_raters: int = 2) -> List[str]:
        """Find window IDs where raters disagree on the assigned class."""
        conflicts: List[str] = []
        for w_id, rater_map in self._annotations.items():
            if len(rater_map) >= min_raters:
                classes = {a.assigned_class for a in rater_map.values()}
                if len(classes) > 1:
                    conflicts.append(w_id)
        return sorted(conflicts)

    def record_adjudication(self, decision: PilotAdjudicationDecision) -> None:
        """Record a senior adjudicator ruling."""
        self._adjudications[decision.window_id] = decision

    def get_adjudication(self, window_id: str) -> Optional[PilotAdjudicationDecision]:
        """Look up adjudication ruling for a window."""
        return self._adjudications.get(window_id)

    def compute_agreement(self, common_window_ids: Sequence[str]) -> Dict[str, Any]:
        """Calculate pairwise Cohen's kappa and multi-rater Fleiss' kappa."""
        if not self.raters or len(self.raters) < 2:
            return {"error": "Agreement calculation requires >= 2 raters."}

        # Filter windows that have annotations from all active raters
        valid_windows = [
            w for w in common_window_ids
            if all(r in self._annotations[w] for r in self.raters)
        ]

        if not valid_windows:
            return {
                "error": "No overlapping windows annotated by all raters.",
                "valid_windows": 0,
            }

        labels_by_rater: Dict[str, List[int]] = {r: [] for r in self.raters}
        ratings_matrix: List[List[int]] = []

        for w in valid_windows:
            row: List[int] = []
            for r in self.raters:
                annot = self._annotations[w][r]
                val = int(annot.assigned_class)
                labels_by_rater[r].append(val)
                row.append(val)
            ratings_matrix.append(row)

        pairwise_cohen: Dict[str, float] = {}
        pairwise_pct: Dict[str, float] = {}

        for i in range(len(self.raters)):
            for j in range(i + 1, len(self.raters)):
                r1 = self.raters[i]
                r2 = self.raters[j]
                pair_key = f"{r1}_vs_{r2}"
                pairwise_cohen[pair_key] = round(
                    calculate_cohens_kappa(labels_by_rater[r1], labels_by_rater[r2], num_classes=5), 4
                )
                pairwise_pct[pair_key] = round(
                    calculate_percentage_agreement(labels_by_rater[r1], labels_by_rater[r2]), 4
                )

        fleiss: Optional[float] = None
        if len(self.raters) >= 3 and len(ratings_matrix) >= 2:
            try:
                fleiss = round(calculate_fleiss_kappa(ratings_matrix, num_classes=5), 4)
            except Exception:
                fleiss = None

        return {
            "total_windows_evaluated": len(valid_windows),
            "num_raters": len(self.raters),
            "pairwise_cohens_kappa": pairwise_cohen,
            "pairwise_percentage_agreement": pairwise_pct,
            "fleiss_kappa": fleiss,
        }


class WorkflowExportValidator:
    """Validates completeness, rater separation, and schema integrity for export."""

    @classmethod
    def validate_and_export(
        cls,
        windows: Sequence[TemporalWindow],
        manager: AnnotatorAssignmentManager,
        output_path: Union[str, Path],
        required_raters: int = 1,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Validate export completeness and save JSON package with SHA-256 manifest.

        Args:
            windows: Master sequence of windows.
            manager: Assignment manager containing annotations.
            output_path: Destination file path for JSON export.
            required_raters: Minimum number of rater annotations required per window.

        Returns:
            Tuple of (is_valid: bool, summary_dict: Dict[str, Any]).
        """
        missing_windows: List[str] = []
        under_annotated_windows: List[str] = []
        conflicts = manager.find_conflicts(min_raters=2)
        unadjudicated_conflicts: List[str] = []

        for w in windows:
            annots = manager.get_annotations_for_window(w.window_id)
            if len(annots) == 0:
                missing_windows.append(w.window_id)
            elif len(annots) < required_raters:
                under_annotated_windows.append(w.window_id)

        for c_id in conflicts:
            if manager.get_adjudication(c_id) is None:
                unadjudicated_conflicts.append(c_id)

        is_valid = (
            len(missing_windows) == 0
            and len(under_annotated_windows) == 0
            and len(unadjudicated_conflicts) == 0
        )

        # Assemble export package
        export_data: Dict[str, Any] = {
            "version": "1.0.0",
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "total_windows": len(windows),
            "annotators": manager.raters,
            "windows": [w.model_dump(mode="json") for w in windows],
            "annotations": {
                w.window_id: [a.model_dump(mode="json") for a in manager.get_annotations_for_window(w.window_id)]
                for w in windows
            },
            "adjudications": {
                c_id: manager.get_adjudication(c_id).model_dump(mode="json")
                for c_id in conflicts
                if manager.get_adjudication(c_id) is not None
            },
        }

        # Calculate checksum
        payload_bytes = json.dumps(export_data, sort_keys=True).encode("utf-8")
        sha256_hash = hashlib.sha256(payload_bytes).hexdigest()
        export_data["checksum_sha256"] = sha256_hash

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2)

        summary = {
            "is_valid": is_valid,
            "total_windows": len(windows),
            "missing_windows": missing_windows,
            "under_annotated_windows": under_annotated_windows,
            "conflicts_count": len(conflicts),
            "unadjudicated_conflicts": unadjudicated_conflicts,
            "export_path": str(out.resolve()),
            "sha256": sha256_hash,
        }

        return is_valid, summary
