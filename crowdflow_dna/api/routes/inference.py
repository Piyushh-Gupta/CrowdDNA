"""FastAPI route handlers for asynchronous inference execution."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import re
import tempfile
from typing import Any, Dict, List

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from crowdflow_dna import config
from crowdflow_dna.api.access import actor
from crowdflow_dna.api.operational_exports import evidence_images, operational_csv, operational_snapshot, with_operations
from crowdflow_dna.api.security import security_store
from crowdflow_dna.api.jobs.manager import (
    InvalidJobStateError,
    JobManager,
    JobNotFoundError,
    SubmissionConflict,
    get_job_manager,
)
from crowdflow_dna.api.storage import StorageLimitError
from crowdflow_dna.api.routes.system import discover_local_samples
from crowdflow_dna.api.routes.live import live_slot_reserved
from crowdflow_dna.api.schemas.inference import (
    InferenceResultDTO,
    JobResponse,
    JobStatusEnum,
    SampleInferenceRequest,
)
from crowdflow_dna.intelligence.engine import analyze_job, explain_job_frame
from crowdflow_dna.intelligence.pdf_report import render_diagnostic_pdf
from crowdflow_dna.intelligence.schemas import CombinedDiagnosticReport, FrameExplanation

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Inference"])

ALLOWED_EXTENSIONS = frozenset({".mp4", ".avi"})
MAX_UPLOAD_SIZE_BYTES = config.MAX_FILE_SIZE_MB * 1024 * 1024


def _public_result(result: InferenceResultDTO) -> InferenceResultDTO:
    return result.model_copy(update={
        "output_video_path": "annotated.mp4" if result.output_video_path else None,
        "source_video_path": "source" + Path(result.source_video_path).suffix if result.source_video_path else None,
    })


def _public_job(job: JobResponse) -> JobResponse:
    return job.model_copy(update={
        "result": _public_result(job.result) if job.result else None,
        "error": "Processing failed. Review local diagnostics." if job.error else None,
        "source_filename": Path(job.source_filename.replace(chr(92), "/")).name if job.source_filename else None,
    })


def _submission_key(request: Request, digest: str) -> tuple[str, str] | None:
    key = request.headers.get("idempotency-key")
    if key is None:
        return None
    if not re.fullmatch(r"[0-9A-Za-z._-]{1,128}", key):
        raise HTTPException(400, "Invalid idempotency key.")
    return key, digest


def _enqueue_error(error: Exception) -> HTTPException:
    if isinstance(error, StorageLimitError):
        return HTTPException(507, "Storage quota or free-space reserve reached.")
    if isinstance(error, SubmissionConflict):
        return HTTPException(409, str(error))
    if isinstance(error, OverflowError):
        return HTTPException(429, "Offline queue capacity reached.")
    logger.error("job_enqueue_failed type=%s", type(error).__name__)
    return HTTPException(500, "Failed to enqueue inference job.")


@router.get(
    "/jobs",
    response_model=List[JobResponse],
    status_code=status.HTTP_200_OK,
    summary="List all inference jobs",
    description="Returns all registered jobs sorted by creation timestamp descending.",
)
def list_jobs(
    request: Request,
    job_manager: JobManager = Depends(get_job_manager),
    summary: bool = Query(False, description="Omit frame-level data from history results."),
) -> List[JobResponse]:
    """Retrieve all jobs in history.

    Args:
        job_manager: Injected JobManager instance.

    Returns:
        List of JobResponse objects sorted newest first.
    """
    visible = security_store().visible(actor(request), "job")
    return [_public_job(job) for job in job_manager.list_jobs(summary=summary, visible=visible)]


@router.post(
    "/inference",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit video for asynchronous crowd inference",
    description="Accepts an MP4 or AVI video file and queues an asynchronous inference job.",
)
async def submit_inference(
    request: Request,
    file: UploadFile = File(..., description="Uploaded video file (.mp4 or .avi)"),
    enable_calibration: bool = Form(
        False, description="Whether to apply ground-plane metric calibration"
    ),
    enable_density_estimation: bool = Form(
        False,
        description="Whether to enable CSRNet continuous density estimation for dense crowd counting",
    ),
    counting_mode: str = Form(
        "discrete_tracking",
        description="Counting mode: discrete_tracking, standalone_density, or hybrid",
    ),
    job_manager: JobManager = Depends(get_job_manager),
) -> JobResponse:
    """Handle video upload and enqueue an asynchronous inference job.

    Args:
        file: Multipart uploaded video file.
        enable_calibration: Optional boolean flag to enable metric calibration.
        enable_density_estimation: Optional boolean flag to enable continuous density estimation.
        counting_mode: Counting strategy: 'discrete_tracking', 'standalone_density', or 'hybrid'.
        job_manager: Injected JobManager instance.

    Returns:
        JobResponse with status 'queued' and unique job_id.

    Raises:
        HTTPException: 400 if the video file format is unsupported.
        HTTPException: 413 if the uploaded file exceeds maximum allowed size.
        HTTPException: 500 if storing the uploaded file fails.
    """
    if live_slot_reserved():
        raise HTTPException(status_code=409, detail="Stop live monitoring before submitting an offline job.")
    identity = actor(request)
    filename = Path((file.filename or "").replace(chr(92), "/")).name
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file format '{suffix}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            ),
        )

    signature = await file.read(12)
    await file.seek(0)
    if not ((suffix == ".mp4" and signature[4:8] == b"ftyp") or
            (suffix == ".avi" and signature[:4] == b"RIFF" and signature[8:12] == b"AVI ")):
        raise HTTPException(400, "The file signature does not match the selected video format.")
    if counting_mode not in {"discrete_tracking", "hybrid", "standalone_density"}:
        raise HTTPException(400, "Unsupported counting mode.")

    upload_dir = Path(tempfile.gettempdir()) / "crowddna_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    fd, temp_path_str = tempfile.mkstemp(
        prefix="crowddna_upload_",
        suffix=suffix,
        dir=str(upload_dir),
    )
    temp_path = Path(temp_path_str)

    bytes_written = 0
    digest = hashlib.sha256(f"{counting_mode}:{enable_calibration}:{enable_density_estimation}:{suffix}".encode())
    try:
        with open(fd, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            f"Uploaded file size exceeds the maximum allowed limit of "
                            f"{config.MAX_FILE_SIZE_MB} MB."
                        ),
                    )
                buffer.write(chunk)
                digest.update(chunk)
    except HTTPException:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    except Exception as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        logger.error("upload_write_failed type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store uploaded video.",
        ) from exc

    effective_density = enable_density_estimation or (
        counting_mode in ("standalone_density", "hybrid")
    )
    effective_mode = counting_mode
    if enable_density_estimation and counting_mode == "discrete_tracking":
        effective_mode = "hybrid"

    try:
        key = _submission_key(request, digest.hexdigest())
        return job_manager.submit_job(
            video_path=temp_path,
            enable_calibration=enable_calibration,
            enable_density_estimation=effective_density,
            counting_mode=effective_mode,
            temp_files=[temp_path],
            source_filename=filename or "upload" + suffix,
            register_owner=lambda job_id: security_store().claim("job", job_id, identity.username),
            owner=identity.username,
            idempotency=key,
        )
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise _enqueue_error(exc) from None


@router.post(
    "/inference/sample",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a verified local sample video for asynchronous crowd inference",
)
def submit_sample_inference(
    payload: SampleInferenceRequest,
    request: Request,
    job_manager: JobManager = Depends(get_job_manager),
) -> JobResponse:
    """Enqueue an asynchronous inference job using a verified local sample video."""
    if live_slot_reserved():
        raise HTTPException(status_code=409, detail="Stop live monitoring before submitting an offline job.")
    allowed_modes = {"discrete_tracking", "standalone_density", "hybrid"}
    if payload.counting_mode not in allowed_modes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported counting_mode '{payload.counting_mode}'. Allowed: {', '.join(sorted(allowed_modes))}.",
        )

    samples = discover_local_samples()
    sample_path = samples.get(payload.sample_id)
    if sample_path is None or not sample_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample video '{payload.sample_id}' not found under data/raw.",
        )

    upload_dir = Path(tempfile.gettempdir()) / "crowddna_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    fd, temp_path_str = tempfile.mkstemp(
        prefix="crowddna_sample_",
        suffix=sample_path.suffix.lower(),
        dir=str(upload_dir),
    )
    os.close(fd)
    temp_path = Path(temp_path_str)
    identity = actor(request)

    effective_density = payload.enable_density_estimation or (
        payload.counting_mode in ("standalone_density", "hybrid")
    )
    try:
        key = _submission_key(request, hashlib.sha256(payload.model_dump_json().encode()).hexdigest())
        shutil.copy2(sample_path, temp_path)
        return job_manager.submit_job(
            video_path=temp_path,
            enable_calibration=payload.enable_calibration,
            enable_density_estimation=effective_density,
            counting_mode=payload.counting_mode,
            temp_files=[temp_path],
            source_filename=sample_path.name,
            register_owner=lambda job_id: security_store().claim("job", job_id, identity.username),
            owner=identity.username,
            idempotency=key,
        )
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise _enqueue_error(exc) from None


@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    status_code=status.HTTP_200_OK,
    summary="Get status and results of an inference job",
)
def get_job(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> JobResponse:
    """Retrieve details and results for a specific inference job.

    Args:
        job_id: UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        JobResponse containing current status, timestamps, and results if completed.

    Raises:
        HTTPException: 404 if the job_id does not exist.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return _public_job(job)


@router.get("/jobs/{job_id}/progress")
def get_job_progress(
    job_id: str,
    after: int = Query(default=0, ge=0),
    job_manager: JobManager = Depends(get_job_manager),
) -> dict[str, Any] | None:
    """Return the latest synchronized provisional preview for the owning account."""
    try:
        return job_manager.get_preview(job_id, after)
    except JobNotFoundError:
        raise HTTPException(404, "Job not found.") from None


@router.get(
    "/jobs/{job_id}/results",
    response_model=InferenceResultDTO,
    status_code=status.HTTP_200_OK,
    summary="Get detailed inference results for a completed job",
)
def get_job_results(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> InferenceResultDTO:
    """Retrieve detailed inference results for a specific completed job.

    Args:
        job_id: UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        InferenceResultDTO containing timeline, metadata, model_info, and calibration status.

    Raises:
        HTTPException: 404 if the job_id does not exist.
        HTTPException: 400 if the job is not yet completed.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status != JobStatusEnum.COMPLETED or job.result is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is in status '{job.status.value}'. Results are available only when completed.",
        )
    return _public_result(job.result)


@router.get(
    "/jobs/{job_id}/video",
    status_code=status.HTTP_200_OK,
    summary="Stream annotated output video for a completed job",
    description="Returns the rendered MP4 video file with bounding boxes, risk zones, and annotations.",
)
def get_job_video(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> FileResponse:
    """Stream the generated annotated video file for a completed job.

    Args:
        job_id: UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        FileResponse streaming the MP4 video with Accept-Ranges headers.

    Raises:
        HTTPException: 404 if the job_id does not exist.
        HTTPException: 400 if the job is not yet completed.
        HTTPException: 404 if the output video was not produced or is missing on disk.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    if job.status != JobStatusEnum.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Job '{job_id}' is in status '{job.status.value}'. "
                f"Annotated video is only available for completed jobs."
            ),
        )

    if not job.result or not job.result.output_video_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Output video for job '{job_id}' is not available.",
        )

    video_path = Path(job.result.output_video_path)
    if not video_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Annotated video file for job '{job_id}' was not found on server storage.",
        )

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=f"annotated_{job_id}.mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@router.delete(
    "/jobs/{job_id}",
    response_model=JobResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel a queued or running inference job",
)
def cancel_job(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> JobResponse:
    """Cancel a queued or running inference job.

    Args:
        job_id: UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        JobResponse with status 'cancelled'.

    Raises:
        HTTPException: 404 if the job_id does not exist.
        HTTPException: 400 if the job is already completed or failed.
    """
    try:
        job = job_manager.cancel_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        return _public_job(job)
    except InvalidJobStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get(
    "/jobs/{job_id}/video/annotated",
    status_code=status.HTTP_200_OK,
    summary="Download or stream annotated video",
)
def get_job_video_annotated(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> FileResponse:
    """Convenience alias for /jobs/{job_id}/video."""
    return get_job_video(job_id=job_id, job_manager=job_manager)


@router.get(
    "/jobs/{job_id}/video/source",
    status_code=status.HTTP_200_OK,
    summary="Stream unannotated source video for interactive canvas playback",
    description="Returns the retained original uploaded/sample video without permanently burned annotations.",
)
def get_job_video_source(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> FileResponse:
    """Stream the retained unannotated source video file for interactive overlay playback."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    if job.status != JobStatusEnum.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Job '{job_id}' is in status '{job.status.value}'. "
                f"Source video is only available for completed jobs."
            ),
        )

    if not job.result or not job.result.source_video_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unannotated source video for job '{job_id}' is unavailable (historical or purged job).",
        )

    src_path = Path(job.result.source_video_path)
    if not src_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unannotated source video file for job '{job_id}' was not found on server storage.",
        )

    suffix = src_path.suffix.lower()
    media_type = "video/x-msvideo" if suffix == ".avi" else "video/mp4"
    return FileResponse(
        path=str(src_path),
        media_type=media_type,
        filename=f"source_{job_id}{suffix or '.mp4'}",
        headers={"Accept-Ranges": "bytes"},
    )


@router.get(
    "/jobs/{job_id}/export/csv",
    status_code=status.HTTP_200_OK,
    summary="Export frame-by-frame inference metrics to CSV",
)
def export_job_csv(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> Response:
    """Export frame-by-frame crowd dynamics metrics as a downloadable CSV file.

    Args:
        job_id: Unique UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        CSV Response with Content-Disposition header.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status != JobStatusEnum.COMPLETED or not job.result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is in status '{job.status.value}'. CSV export is available only for completed jobs.",
        )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "frame_index",
        "timestamp_s",
        "pedestrian_count",
        "active_tracks",
        "unique_identities",
        "density_ped_m2",
        "mean_speed_mps",
        "density_assisted_count",
        "density_map_count",
        "estimation_method",
        "bbox_coverage_proxy",
        "flow_order_param",
        "stagnant_ratio",
        "counterflow_ratio",
        "risk_label",
        "risk_confidence",
        "status",
        "source_frame_index",
    ])

    source_fps = 30.0
    sample_rate = 1
    if job.result.metadata:
        if job.result.metadata.fps > 0:
            source_fps = float(job.result.metadata.fps)
        if job.result.metadata.sample_rate and job.result.metadata.sample_rate > 0:
            sample_rate = int(job.result.metadata.sample_rate)
    effective_fps = source_fps / float(sample_rate)
    is_calibrated = bool(job.result.calibration and job.result.calibration.is_calibrated)

    for entry in job.result.timeline:
        if getattr(entry, "timestamp_s", None) is not None:
            t_s = round(float(entry.timestamp_s), 3)  # type: ignore[arg-type]
        else:
            t_s = round(float(entry.frame_index) / max(1e-6, effective_fps), 3)
        src_frame_idx = (
            int(entry.source_frame_index)
            if getattr(entry, "source_frame_index", None) is not None
            else (int(entry.frame_index) * sample_rate + 1)
        )

        if entry.predictions:
            pred0 = entry.predictions[0]
            pred_status = str(getattr(pred0, "status", "AVAILABLE"))
            if (
                pred_status == "CALIBRATION_REQUIRED"
                or str(pred0.label).upper() == "CALIBRATION_REQUIRED"
                or (job.result.calibration is not None and not is_calibrated and pred_status != "AVAILABLE")
            ):
                risk_label = "CALIBRATION_REQUIRED"
                risk_conf_val: Any = ""
            else:
                risk_label = pred0.label
                risk_conf_val = round(pred0.confidence, 3)
        else:
            risk_label = entry.status or "INSUFFICIENT_DATA"
            risk_conf_val = ""

        writer.writerow([
            entry.frame_index,
            t_s,
            entry.pedestrian_count if entry.pedestrian_count is not None else "",
            entry.active_tracks if entry.active_tracks is not None else "",
            entry.unique_identities if entry.unique_identities is not None else "",
            round(entry.density_ped_m2, 4) if entry.density_ped_m2 is not None else "",
            round(entry.mean_speed_mps, 4) if entry.mean_speed_mps is not None else "",
            entry.density_assisted_count if entry.density_assisted_count is not None else "",
            round(entry.density_map_count, 2) if entry.density_map_count is not None else "",
            entry.estimation_method or "",
            round(entry.bbox_coverage_proxy, 4) if entry.bbox_coverage_proxy is not None else "",
            round(entry.flow_order_param, 4) if entry.flow_order_param is not None else "",
            round(entry.stagnant_ratio, 4) if entry.stagnant_ratio is not None else "",
            round(entry.counterflow_ratio, 4) if entry.counterflow_ratio is not None else "",
            risk_label,
            risk_conf_val,
            entry.status,
            src_frame_idx,
        ])

    csv_data = output.getvalue()
    operations = operational_snapshot("job", job_id)
    if operations:
        output.seek(0)
        csv_data = "".join(operational_csv(output, operations, "source_frame_index"))
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="crowddna_job_{job_id}_export.csv"'},
    )


@router.get(
    "/jobs/{job_id}/export/json",
    status_code=status.HTTP_200_OK,
    summary="Export complete job results as JSON",
)
def export_job_json(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> Response:
    """Export complete job telemetry and results as a downloadable JSON file.

    Args:
        job_id: Unique UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        JSON Response with Content-Disposition header.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status != JobStatusEnum.COMPLETED or not job.result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is in status '{job.status.value}'. JSON export is available only for completed jobs.",
        )

    export = _public_result(job.result).model_copy(update={"job_id": job.job_id, "status": job.status.value})
    operations = operational_snapshot("job", job_id)
    return Response(
        content=json.dumps({**export.model_dump(mode="json"), "operational_review": operations}, indent=2)
        if operations else export.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="crowddna_job_{job_id}_results.json"'},
    )


@router.get(
    "/jobs/{job_id}/export/mot",
    status_code=status.HTTP_200_OK,
    summary="Export per-object tracking predictions in MOTChallenge format",
)
def export_job_mot(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> Response:
    """Export standard MOTChallenge tracking predictions using 1-based source frame indices."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status != JobStatusEnum.COMPLETED or not job.result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is in status '{job.status.value}'. MOT export is available only for completed jobs.",
        )

    mot_rows = getattr(job.result, "mot_predictions", None) or []
    if mot_rows:
        lines = [
            f"{int(r.get('frame', 0))},{int(r.get('track_id', -1))},"
            f"{float(r.get('x', 0.0)):.2f},{float(r.get('y', 0.0)):.2f},"
            f"{float(r.get('w', 0.0)):.2f},{float(r.get('h', 0.0)):.2f},"
            f"{float(r.get('conf', 0.0)):.4f},-1,-1,-1\n"
            for r in sorted(mot_rows, key=lambda r: (int(r.get("frame", 0)), int(r.get("track_id", -1))))
        ]
        mot_text = "".join(lines)
    else:
        storage_dir = getattr(job_manager, "_storage_dir", None)
        mot_file = Path(storage_dir) / job_id / "predictions_mot.txt" if storage_dir else None
        if mot_file and mot_file.is_file():
            mot_text = mot_file.read_text(encoding="utf-8")
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Per-object MOT predictions were not recorded for job '{job_id}'.",
            )

    return Response(
        content=mot_text,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="crowddna_job_{job_id}_mot.txt"'},
    )


def _completed_job(job_id: str, job_manager: JobManager) -> JobResponse:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status != JobStatusEnum.COMPLETED or not job.result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is in status '{job.status.value}'. Report is available only for completed jobs.",
        )
    return job


def _resolved_mot_rows(job: JobResponse, job_manager: JobManager) -> list[dict[str, Any]]:
    if job.result and getattr(job.result, "mot_predictions", None):
        return list(job.result.mot_predictions)
    storage_dir = getattr(job_manager, "_storage_dir", None)
    base_dir = Path(storage_dir).resolve() if storage_dir else None
    mot_file = base_dir / job.job_id / "predictions_mot.txt" if base_dir else None
    if not mot_file or not mot_file.is_file() or mot_file.resolve().parent != (base_dir / job.job_id):
        return []
    rows: list[dict[str, Any]] = []
    for line in mot_file.read_text(encoding="utf-8").splitlines():
        parts = line.split(",")
        if len(parts) < 7:
            continue
        try:
            rows.append({
                "frame": int(float(parts[0])),
                "track_id": int(float(parts[1])),
                "x": float(parts[2]),
                "y": float(parts[3]),
                "w": float(parts[4]),
                "h": float(parts[5]),
                "conf": float(parts[6]),
            })
        except ValueError:
            continue
    return rows


@router.get(
    "/jobs/{job_id}/report",
    response_model=CombinedDiagnosticReport,
    status_code=status.HTTP_200_OK,
    summary="Generate structured diagnostic crowd intelligence report",
)
def get_job_report(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> CombinedDiagnosticReport:
    """Compute a grounded, video-level CrowdDNA intelligence report for a completed job."""
    job = _completed_job(job_id, job_manager)
    if job.result and not job.result.mot_predictions:
        mot_rows = _resolved_mot_rows(job, job_manager)
        if mot_rows:
            job = job.model_copy(update={"result": job.result.model_copy(update={"mot_predictions": mot_rows})})
    return with_operations(analyze_job(job), "job", job_id)


@router.get(
    "/jobs/{job_id}/explain/{frame_index}",
    response_model=FrameExplanation,
    status_code=status.HTTP_200_OK,
    summary="Generate on-demand explanation for one analyzed frame",
)
def get_job_frame_explanation(
    job_id: str,
    frame_index: int,
    job_manager: JobManager = Depends(get_job_manager),
) -> FrameExplanation:
    """Explain measured conditions, frame-to-frame changes, and limitations for one sampled index."""
    job = _completed_job(job_id, job_manager)
    timeline = job.result.timeline if job.result else []
    if not timeline or not (0 <= frame_index < len(timeline)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sampled frame index {frame_index} is out of range for job '{job_id}'.",
        )
    return explain_job_frame(job, frame_index)


@router.get(
    "/jobs/{job_id}/export/pdf",
    status_code=status.HTTP_200_OK,
    summary="Download formatted multi-page PDF intelligence report",
)
def export_job_pdf(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> Response:
    """Render and download a formatted multi-page PDF intelligence report for a completed job."""
    job = _completed_job(job_id, job_manager)
    mot_rows = _resolved_mot_rows(job, job_manager)
    if job.result and mot_rows and not job.result.mot_predictions:
        job = job.model_copy(update={"result": job.result.model_copy(update={"mot_predictions": mot_rows})})
    report = with_operations(analyze_job(job), "job", job_id)

    video_path: Path | None = None
    storage_dir = getattr(job_manager, "_storage_dir", None)
    if storage_dir:
        job_dir = Path(storage_dir).resolve() / job_id
        for candidate_name in ("source.mp4", "source.avi", "annotated.mp4", "output_annotated.mp4"):
            candidate = job_dir / candidate_name
            if candidate.is_file() and candidate.resolve() == candidate:
                video_path = candidate
                break

    timeline_dicts = [entry.model_dump() for entry in (job.result.timeline if job.result else [])]
    pdf_bytes = render_diagnostic_pdf(
        report,
        timeline_dicts,
        video_path=video_path,
        mot_rows=mot_rows,
        operational_images=evidence_images(report, "job"),
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="crowddna_job_{job_id}_report.pdf"'},
    )


@router.delete(
    "/jobs/{job_id}/purge",
    status_code=status.HTTP_200_OK,
    summary="Permanently delete job and associated storage",
)
def purge_job(
    job_id: str,
    request: Request,
    job_manager: JobManager = Depends(get_job_manager),
) -> Dict[str, Any]:
    """Purge a completed, failed, or cancelled job from persistent history and disk.

    Args:
        job_id: Unique UUID string identifying the job.
        job_manager: Injected JobManager instance.

    Returns:
        Confirmation dictionary with deleted status.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status in {JobStatusEnum.QUEUED, JobStatusEnum.RUNNING}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot purge a running job. Cancel it first.",
        )
    deleted = job_manager.delete_job(job_id)
    if not deleted:
        raise HTTPException(409, "Cleanup is pending or the stored job could not be removed.")
    from crowdflow_dna.api.routes.operations import invalidate_passage_cache
    from crowdflow_dna.api.spatial_archive import invalidate_media_cache

    invalidate_passage_cache("job", job_id)
    if job_manager._storage_dir is not None:
        invalidate_media_cache(job_manager._storage_dir / job_id)
    security_store().remove_artifact("job", job_id, actor(request).username, "job_deleted")
    return {"job_id": job_id, "purged": deleted}
