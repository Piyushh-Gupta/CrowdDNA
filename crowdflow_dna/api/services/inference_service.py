"""Inference service bridging JobManager and CrowdFlowPipeline.

Executes crowd analysis vision pipelines in background workers,
converts pipeline domain models to API DTOs, and updates job state.
"""

from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional

from crowdflow_dna.api.jobs.progress import progress_observer
from crowdflow_dna.api.schemas.inference import (
    CalibrationStatusDTO,
    IndicatorDTO,
    InferenceResultDTO,
    ModelInfoDTO,
    RegionMeasurementDTO,
    RiskPredictionDTO,
    TimelineEntryDTO,
    VideoMetadataDTO,
)
from crowdflow_dna.calibration import CalibrationConfig
from crowdflow_dna.live.admission import inference_admission
from crowdflow_dna.pipeline import CrowdFlowPipeline

logger = logging.getLogger(__name__)


class InferenceService:
    """Service that executes crowd inference pipelines and reports status to JobManager."""

    def __init__(
        self,
        job_manager: Optional[Any] = None,
        pipeline_factory: Optional[Callable[..., CrowdFlowPipeline]] = None,
    ) -> None:
        """Initialise the inference service.

        Args:
            job_manager: Optional JobManager instance. If None, resolves the singleton.
            pipeline_factory: Callable that creates a CrowdFlowPipeline instance.
        """
        self._job_manager = job_manager
        self._pipeline_factory = pipeline_factory or CrowdFlowPipeline

    @property
    def job_manager(self) -> Any:
        """Return the JobManager instance."""
        if self._job_manager is None:
            from crowdflow_dna.api.jobs.manager import get_job_manager

            self._job_manager = get_job_manager()
        return self._job_manager

    def run_inference(
        self,
        job_id: str,
        video_path: str,
        enable_calibration: bool = False,
        cancel_event: Optional[threading.Event] = None,
        calibration_config: Optional[CalibrationConfig] = None,
        enable_density_estimation: bool = False,
        counting_mode: str = "discrete_tracking",
    ) -> Optional[InferenceResultDTO]:
        """Execute the CrowdFlowPipeline for a given job.

        Args:
            job_id: Unique identifier for the job.
            video_path: Path to the temporary video file to process.
            enable_calibration: Whether to apply ground-plane metric calibration.
            cancel_event: Optional threading event indicating cancellation.
            calibration_config: Optional verified CalibrationConfig instance.
            enable_density_estimation: Whether to enable CSRNet continuous density estimation.
            counting_mode: Counting strategy ('discrete_tracking', 'standalone_density', or 'hybrid').

        Returns:
            InferenceResultDTO if successful, or None if cancelled.

        Raises:
            Exception: Any exception raised by CrowdFlowPipeline during processing.
        """
        logger.info("inference_started id=%s mode=%s", job_id, counting_mode)

        if cancel_event is not None and cancel_event.is_set():
            logger.info("Job %s cancelled before pipeline execution.", job_id)
            return None

        self.job_manager.mark_running(job_id)

        if cancel_event is not None and cancel_event.is_set():
            logger.info("Job %s cancelled after mark_running.", job_id)
            return None

        # Build calibration config (strictly fail-closed Mode A unless verified GCPs supplied)
        if enable_calibration and calibration_config is not None:
            calibration_config.validate()
            active_calibration_config = calibration_config
        elif enable_calibration:
            logger.warning(
                "enable_calibration=True rejected: no verified physical ground-control points "
                "supplied. Refusing placeholder homography and enforcing fail-closed Mode A."
            )
            active_calibration_config = CalibrationConfig(enabled=False)
        else:
            active_calibration_config = CalibrationConfig(enabled=False)

        model_path = os.environ.get("CROWDDNA_MODEL_PATH")
        if not model_path:
            # Default to the trained M2 Random Forest baseline if available, otherwise Fruin rule baseline
            default_m2_model = Path("models/crowddna_rf_v1.joblib")
            if default_m2_model.is_file():
                model_path = str(default_m2_model)
            else:
                model_path = "rules" 

        use_density = enable_density_estimation or (counting_mode in ("standalone_density", "hybrid"))
        pipeline_kwargs: Dict[str, Any] = {
            "model_path": model_path,
            "calibration_config": active_calibration_config,
            "use_density_estimator": use_density,
        }
        try:
            underlying = getattr(self._pipeline_factory, "__init__", self._pipeline_factory)
            sig = inspect.signature(underlying)
            if "counting_mode" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                pipeline_kwargs["counting_mode"] = counting_mode
            if "cancel_event" in sig.parameters:
                pipeline_kwargs["cancel_event"] = cancel_event
            if "frame_observer" in sig.parameters:
                pipeline_kwargs["frame_observer"] = progress_observer(
                    lambda preview: self.job_manager.publish_preview(job_id, preview)
                )
        except (ValueError, TypeError):
            pass

        pipeline = self._pipeline_factory(**pipeline_kwargs)

        if cancel_event is not None and cancel_event.is_set():
            logger.info("Job %s cancelled right before pipeline.run.", job_id)
            return None

        try:
            with inference_admission.offline():
                pipeline_result = pipeline.run(video_path)
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                logger.info("Job %s cancelled during pipeline execution.", job_id)
                return None
            self.job_manager.mark_failed(job_id, str(exc))
            raise

        if cancel_event is not None and cancel_event.is_set():
            logger.info("Job %s cancelled immediately after pipeline.run.", job_id)
            return None

        result_dto = self.convert_result_to_dto(pipeline_result)
        self.job_manager.mark_completed(job_id, result_dto)
        return result_dto

    @staticmethod
    def convert_result_to_dto(pipeline_result: Any) -> InferenceResultDTO:
        """Convert a pipeline PipelineResult into an InferenceResultDTO.

        Args:
            pipeline_result: PipelineResult or compatible object.

        Returns:
            InferenceResultDTO containing timeline, metadata, and output video path.
        """
        timeline_entries: list[TimelineEntryDTO] = []
        raw_timeline = getattr(pipeline_result, "timeline", []) or []
        for entry in raw_timeline:
            preds: list[RiskPredictionDTO] = []
            for pred in getattr(entry, "predictions", []) or []:
                raw_status = getattr(pred, "status", "AVAILABLE")
                status_str = raw_status.value if hasattr(raw_status, "value") else str(raw_status)
                raw_scope = getattr(pred, "scope", "SCENE")
                scope_str = raw_scope.value if hasattr(raw_scope, "value") else str(raw_scope)

                preds.append(
                    RiskPredictionDTO(
                        region_id=int(getattr(pred, "region_id", 0)),
                        label=str(getattr(pred, "label", "Safe")),
                        confidence=float(getattr(pred, "confidence", 0.0)),
                        status=status_str,
                        scope=scope_str,
                        estimated_density=getattr(pred, "estimated_density", None),
                        mean_speed=getattr(pred, "mean_speed", None),
                    )
                )
            
            raw_entry_status = getattr(entry, "status", "AVAILABLE")
            entry_status_str = raw_entry_status.value if hasattr(raw_entry_status, "value") else str(raw_entry_status)
            raw_entry_scope = getattr(entry, "scope", "SCENE")
            entry_scope_str = raw_entry_scope.value if hasattr(raw_entry_scope, "value") else str(raw_entry_scope)

            # Map region measurements
            reg_dtos: list[RegionMeasurementDTO] = []
            for rm in getattr(entry, "region_measurements", []) or []:
                if isinstance(rm, dict):
                    reg_dtos.append(
                        RegionMeasurementDTO(
                            region_id=str(rm.get("region_id", "global")),
                            region_name=str(rm.get("region_name", "Global Scene")),
                            pedestrian_count=int(rm.get("pedestrian_count", 0)),
                            occupancy_ratio=float(rm.get("occupancy_ratio", 0.0)),
                            bbox_coverage_proxy=float(rm.get("bbox_coverage_proxy", 0.0)),
                            stagnant_ratio=float(rm.get("stagnant_ratio", 0.0)),
                            counterflow_ratio=float(rm.get("counterflow_ratio", 0.0)),
                            flow_order_param=float(rm.get("flow_order_param", 0.0)),
                            mean_speed_px_s=float(rm.get("mean_speed_px_s", 0.0)),
                            status=str(rm.get("status", "VALID")),
                        )
                    )
                else:
                    reg_dtos.append(
                        RegionMeasurementDTO(
                            region_id=str(getattr(rm, "region_id", "global")),
                            region_name=str(getattr(rm, "region_name", "Global Scene")),
                            pedestrian_count=int(getattr(rm, "pedestrian_count", 0)),
                            occupancy_ratio=float(getattr(rm, "occupancy_ratio", 0.0)),
                            bbox_coverage_proxy=float(getattr(rm, "bbox_coverage_proxy", 0.0)),
                            bbox_union_coverage_proxy=getattr(rm, "bbox_union_coverage_proxy", None),
                            stagnant_ratio=float(getattr(rm, "stagnant_ratio", 0.0)),
                            counterflow_ratio=float(getattr(rm, "counterflow_ratio", 0.0)),
                            flow_order_param=float(getattr(rm, "flow_order_param", 0.0)),
                            mean_speed_px_s=float(getattr(rm, "mean_speed_px_s", 0.0)),
                            status=str(getattr(rm, "status", "VALID")),
                        )
                    )

            # Map indicators
            ind_dtos: list[IndicatorDTO] = []
            for ind in getattr(entry, "indicators", []) or []:
                if isinstance(ind, dict):
                    raw_st = ind.get("state", "NORMAL")
                    st_str = raw_st.value if hasattr(raw_st, "value") else str(raw_st)
                    ind_dtos.append(
                        IndicatorDTO(
                            indicator_id=str(ind.get("indicator_id", "")),
                            name=str(ind.get("name", "")),
                            state=st_str,
                            value=float(ind.get("value", 0.0)),
                            unit=str(ind.get("unit", "")),
                            region_id=str(ind.get("region_id", "global")),
                            timestamp_s=float(ind.get("timestamp_s", 0.0)),
                            window_duration_s=float(ind.get("window_duration_s", 3.0)),
                            explanation=str(ind.get("explanation", "")),
                            confidence=float(ind.get("confidence", 0.0)),
                            evidence_quality=ind.get("evidence_quality"),
                            confidence_semantics=ind.get("confidence_semantics"),
                            validation_status=ind.get("validation_status"),
                            evidence=dict(ind.get("evidence", {}) or {}),
                            metadata=dict(ind.get("metadata", {}) or {}),
                        )
                    )
                else:
                    raw_st = getattr(ind, "state", "NORMAL")
                    st_str = raw_st.value if hasattr(raw_st, "value") else str(raw_st)
                    ind_dtos.append(
                        IndicatorDTO(
                            indicator_id=str(getattr(ind, "indicator_id", "")),
                            name=str(getattr(ind, "name", "")),
                            state=st_str,
                            value=float(getattr(ind, "value", 0.0)),
                            unit=str(getattr(ind, "unit", "")),
                            region_id=str(getattr(ind, "region_id", "global")),
                            timestamp_s=float(getattr(ind, "timestamp_s", 0.0)),
                            window_duration_s=float(getattr(ind, "window_duration_s", 3.0)),
                            explanation=str(getattr(ind, "explanation", "")),
                            confidence=float(getattr(ind, "confidence", 0.0)),
                            evidence_quality=getattr(ind, "evidence_quality", None),
                            confidence_semantics=getattr(ind, "confidence_semantics", None),
                            validation_status=getattr(ind, "validation_status", None),
                            evidence=dict(getattr(ind, "evidence", {}) or {}),
                            metadata=dict(getattr(ind, "metadata", {}) or {}),
                        )
                    )

            timeline_entries.append(
                TimelineEntryDTO(
                    frame_index=int(getattr(entry, "frame_index", 0)),
                    source_frame_index=getattr(entry, "source_frame_index", None),
                    timestamp_s=getattr(entry, "timestamp_s", None),
                    predictions=preds,
                    status=entry_status_str,
                    scope=entry_scope_str,
                    density_ped_m2=getattr(entry, "density_ped_m2", None),
                    mean_speed_mps=getattr(entry, "mean_speed_mps", None),
                    pedestrian_count=getattr(entry, "pedestrian_count", None),
                    active_tracks=getattr(entry, "active_tracks", None),
                    unique_identities=getattr(entry, "unique_identities", None),
                    bbox_coverage_proxy=getattr(entry, "bbox_coverage_proxy", None),
                    flow_order_param=getattr(entry, "flow_order_param", None),
                    stagnant_ratio=getattr(entry, "stagnant_ratio", None),
                    counterflow_ratio=getattr(entry, "counterflow_ratio", None),
                    density_mode=getattr(entry, "density_mode", None),
                    region_measurements=reg_dtos,
                    indicators=ind_dtos,
                    density_assisted_count=getattr(entry, "density_assisted_count", None),
                    density_map_count=getattr(entry, "density_map_count", None),
                    estimation_method=getattr(entry, "estimation_method", "DISCRETE_TRACK"),
                )
            )

        meta_raw = getattr(pipeline_result, "metadata", {}) or {}
        extra_meta = {
            k: v
            for k, v in meta_raw.items()
            if k not in {"fps", "width", "height", "frame_count", "duration_seconds", "sample_rate"}
        }
        metadata_dto = VideoMetadataDTO(
            fps=float(meta_raw.get("fps", 0.0)),
            width=int(meta_raw.get("width", 0)),
            height=int(meta_raw.get("height", 0)),
            frame_count=int(meta_raw.get("frame_count", 0)),
            duration_seconds=float(meta_raw.get("duration_seconds", 0.0)),
            sample_rate=int(meta_raw.get("sample_rate", 1)),
            **extra_meta,
        )

        model_info_dto = None
        raw_model_info = getattr(pipeline_result, "model_info", None)
        if raw_model_info is not None:
            model_info_dto = ModelInfoDTO(
                name=str(getattr(raw_model_info, "name", "RandomForest")),
                version=str(getattr(raw_model_info, "version", "m2_rf_v1")),
                tier=int(getattr(raw_model_info, "tier", 2)),
                backend=str(getattr(raw_model_info, "backend", "RandomForest")),
                is_calibrated=bool(getattr(raw_model_info, "is_calibrated", True)),
            )

        calib_dto = None
        raw_calib = getattr(pipeline_result, "calibration", None)
        if raw_calib is not None:
            calib_dto = CalibrationStatusDTO(
                is_calibrated=bool(getattr(raw_calib, "is_calibrated", False)),
                calibrated_area_m2=getattr(raw_calib, "calibrated_area_m2", None),
                reprojection_error_m=getattr(raw_calib, "reprojection_error_m", None),
                calibration_method=str(getattr(raw_calib, "calibration_method", "uncalibrated")),
            )

        output_path = getattr(pipeline_result, "output_video_path", None)
        mot_preds = list(getattr(pipeline_result, "mot_predictions", []) or [])
        return InferenceResultDTO(
            output_video_path=str(output_path) if output_path else None,
            timeline=timeline_entries,
            metadata=metadata_dto,
            model_info=model_info_dto,
            calibration=calib_dto,
            mot_predictions=mot_preds,
            has_mot_predictions=bool(mot_preds),
        )


_service_singleton: Optional[InferenceService] = None
_service_lock = threading.Lock()


def get_inference_service() -> InferenceService:
    """Return the global InferenceService singleton instance."""
    global _service_singleton
    with _service_lock:
        if _service_singleton is None:
            _service_singleton = InferenceService()
        return _service_singleton


def set_inference_service(service: Optional[InferenceService]) -> None:
    """Set the global InferenceService instance (for testing/mocking)."""
    global _service_singleton
    with _service_lock:
        _service_singleton = service
