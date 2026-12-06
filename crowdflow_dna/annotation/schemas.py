"""Annotation schemas and data models for empirical ground-truth validation.

Defines the 7-class crowd flow taxonomy, temporal window annotations,
event change-point boundaries, and multi-annotator session tracking.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class FlowStateClass(IntEnum):
    """Seven operational crowd flow state classes grounded in pedestrian dynamics.

    Class definitions reflect observable behavioral indicators from Fruin (1971),
    Weidmann (1993), and Helbing et al. (2007).
    """

    FREE_FLOW = 0                  # LOS A-C: Unconstrained walking, open personal space
    INCREASING_CONCENTRATION = 1   # LOS D: Density visibly rising, platooning, conscious passing
    IMPEDED_FLOW = 2               # LOS E: Heavily restricted walking, locked lanes, frequent pauses
    BOTTLENECK_FORMATION = 3       # Spatial convergence, fan-shaped crowd wedge upstream of constriction
    FLOW_BREAKDOWN = 4             # LOS F: Stop-and-go shockwaves, involuntary halts
    PERSISTENT_RESTRICTION = 5     # Stagnant jam, near-zero egress, lateral shuffling in place
    DANGEROUS_COMPRESSION = 6      # Restricted Class: Physical packing, torso contact (requires incident record)

    @classmethod
    def to_3class(cls, flow_class: int | FlowStateClass) -> int:
        """Map 7-class operational state into 3-class macro baseline regime.

        0: Safe / Unconstrained (Classes 0, 1)
        1: Congesting / Bottleneck (Classes 2, 3)
        2: Severe Gridlock / Breakdown (Classes 4, 5, 6)

        Args:
            flow_class: Input 7-class index or enum.

        Returns:
            Integer class in {0, 1, 2}.
        """
        val = int(flow_class)
        if val in (0, 1):
            return 0
        elif val in (2, 3):
            return 1
        elif val in (4, 5, 6):
            return 2
        raise ValueError(f"Invalid FlowStateClass value: {flow_class}")


class WindowAnnotation(BaseModel):
    """Ground-truth annotation assigned to a temporal sliding window."""

    model_config = ConfigDict(extra="ignore")

    window_id: str = Field(..., description="Unique window identifier (e.g. 'PETS_S2L1_W0001')")
    sequence_id: str = Field(..., description="Video sequence identifier")
    start_frame: int = Field(..., description="Inclusive starting frame index")
    end_frame: int = Field(..., description="Inclusive ending frame index")
    annotator_id: str = Field(..., description="Certified annotator identifier")
    assigned_class: FlowStateClass = Field(
        ...,
        description="Assigned 7-class crowd flow state enum or int",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Annotator self-reported confidence score [0.0, 1.0]",
    )
    attributes: List[str] = Field(
        default_factory=list,
        description="Behavioral tags, e.g. ['voluntary_pausing', 'ordered_queuing', 'shockwave']",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Qualitative commentary on ambiguous visual cues",
    )


class ChangePointBoundary(BaseModel):
    """Temporal change-point marking a macroscopic transition between crowd states."""

    model_config = ConfigDict(extra="ignore")

    sequence_id: str = Field(..., description="Video sequence identifier")
    transition_type: str = Field(
        ...,
        description="Transition nature, e.g. 'onset_congestion', 'onset_breakdown', 'dissipation'",
    )
    frame_index: int = Field(..., description="Frame index where transition begins")
    timestamp_s: float = Field(..., description="Video timestamp in seconds")
    annotator_id: str = Field(..., description="Certified annotator identifier")
    rationale: str = Field(
        ...,
        description="Observable behavioral indicators justifying the boundary",
    )


class AnnotationSession(BaseModel):
    """Complete multi-annotator session containing window annotations and change-points."""

    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(..., description="Unique session identifier")
    dataset_name: str = Field(..., description="Target dataset identifier (e.g. 'pets2009')")
    sequence_id: str = Field(..., description="Target sequence identifier")
    annotator_ids: List[str] = Field(..., description="List of certified annotator IDs in this session")
    window_annotations: List[WindowAnnotation] = Field(
        default_factory=list,
        description="List of window-level annotations",
    )
    change_points: List[ChangePointBoundary] = Field(
        default_factory=list,
        description="List of recorded state transition change-points",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC creation timestamp",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Session metadata (window size, step size, tool version)",
    )
