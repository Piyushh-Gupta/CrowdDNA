"""CrowdDNA Ground Truth & Annotation Subsystem.

Provides schemas, inter-annotator agreement metrics, and quality adjudication
workflows for empirical crowd flow state validation in Milestone M3.
"""

from crowdflow_dna.annotation.agreement import (
    calculate_cohens_kappa,
    calculate_fleiss_kappa,
    calculate_percentage_agreement,
    detect_borderline_consensus,
)
from crowdflow_dna.annotation.quality import (
    AdjudicationDecision,
    AdjudicationLog,
    MultiAnnotatorVerifier,
)
from crowdflow_dna.annotation.schemas import (
    AnnotationSession,
    ChangePointBoundary,
    FlowStateClass,
    WindowAnnotation,
)
from crowdflow_dna.annotation.workflow import (
    AnnotatorAssignmentManager,
    PilotAdjudicationDecision,
    PilotAnnotation,
    PilotFlowClass,
    TemporalWindow,
    WindowExtractor,
    WorkflowExportValidator,
    generate_window_id,
)

__all__ = [
    "AdjudicationDecision",
    "AdjudicationLog",
    "AnnotationSession",
    "AnnotatorAssignmentManager",
    "ChangePointBoundary",
    "FlowStateClass",
    "MultiAnnotatorVerifier",
    "PilotAdjudicationDecision",
    "PilotAnnotation",
    "PilotFlowClass",
    "TemporalWindow",
    "WindowAnnotation",
    "WindowExtractor",
    "WorkflowExportValidator",
    "calculate_cohens_kappa",
    "calculate_fleiss_kappa",
    "calculate_percentage_agreement",
    "detect_borderline_consensus",
    "generate_window_id",
]
