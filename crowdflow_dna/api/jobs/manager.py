"""In-memory thread-safe JobManager for asynchronous inference execution.

Manages background thread execution via ThreadPoolExecutor, status tracking,
cancellation tokens, and temporary file cleanup.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Union
import uuid

from crowdflow_dna.api.storage import StorageLimitError, artifact_id, check_storage
from crowdflow_dna.api.schemas.inference import (
    InferenceResultDTO,
    JobResponse,
    JobStatusEnum,
)
from crowdflow_dna.errors import CrowdFlowError
from crowdflow_dna.live.admission import inference_admission

logger = logging.getLogger(__name__)


class JobError(CrowdFlowError):
    """Base exception for job management errors."""


class JobNotFoundError(JobError):
    """Raised when a specified job ID is not found."""


class InvalidJobStateError(JobError):
    """Raised when an operation is invalid for the current job state."""


class SubmissionConflict(JobError):
    """Raised when a request conflicts with existing inference work."""


@dataclass
class JobRecord:
    """Internal state representation for an asynchronous job."""

    job_id: str
    status: JobStatusEnum
    created_at: datetime
    source_filename: Optional[str] = None
    counting_mode: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    result: Optional[InferenceResultDTO] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: Optional[concurrent.futures.Future[Any]] = None
    temp_files: List[Path] = field(default_factory=list)
    source_video_path: Optional[Path] = None
    owner: str | None = None
    preview: dict[str, Any] | None = None

    def to_response(self, summary: bool = False) -> JobResponse:
        """Build a full job response or omit frame data for history listings."""
        result = self.result
        if summary and result is not None:
            peak = result.peak_count
            if peak is None:
                peak = max(
                    (
                        next(count for count in (
                            entry.density_assisted_count, entry.active_tracks, entry.pedestrian_count, 0,
                        ) if count is not None)
                        for entry in result.timeline
                    ),
                    default=0,
                )
            result = InferenceResultDTO(
                output_video_path=result.output_video_path,
                source_video_path=result.source_video_path,
                has_source_video=result.has_source_video,
                has_mot_predictions=result.has_mot_predictions,
                metadata=result.metadata,
                calibration=result.calibration,
                model_info=result.model_info,
                peak_count=max(0, peak),
            )
        return JobResponse(
            job_id=self.job_id,
            status=self.status,
            source_filename=self.source_filename,
            counting_mode=self.counting_mode,
            created_at=self.created_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
            error=self.error,
            result=result,
        )


class JobManager:
    """Thread-safe in-memory manager for background inference jobs.

    Coordinates task submission, background execution via a fixed-size
    ThreadPoolExecutor, status queries, graceful cancellation, and automatic
    temporary file cleanup.
    """

    def __init__(
        self,
        max_workers: int = 2,
        inference_service: Optional[Any] = None,
        storage_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialise the JobManager.

        Args:
            max_workers: Maximum number of concurrent background execution threads.
            inference_service: Optional InferenceService instance. If not provided,
                lazily loaded upon request.
            storage_dir: Optional persistent directory on disk for storing job JSON
                metadata and output videos. If None, operates purely in memory.
        """
        self._max_workers = max_workers
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="crowddna-inference-worker",
        )
        self._jobs: Dict[str, JobRecord] = {}
        self._pending: set[concurrent.futures.Future[Any]] = set()
        self._submissions: dict[tuple[str, str], tuple[str, str]] = {}
        self._lock = threading.RLock()
        self._inference_service = inference_service
        self._storage_dir: Optional[Path] = (
            Path(storage_dir) if storage_dir is not None else None
        )
        if self._storage_dir is not None:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            self._load_persisted_jobs()

    def _load_persisted_jobs(self) -> None:
        """Load previously persisted jobs from disk into memory."""
        if self._storage_dir is None or not self._storage_dir.is_dir():
            return
        with self._lock:
            for job_dir in self._storage_dir.resolve().iterdir():
                if not job_dir.is_dir() or job_dir.is_symlink():
                    continue
                job_file = job_dir / "job.json"
                if not job_file.is_file() or job_file.resolve() != job_file:
                    continue
                try:
                    raw_text = job_file.read_text(encoding="utf-8")
                    resp = JobResponse.model_validate_json(raw_text)
                    if artifact_id("job", resp.job_id) != job_dir.name:
                        continue

                    # Reconcile interrupted states from prior server process
                    status = resp.status
                    error = resp.error
                    completed_at = resp.completed_at
                    if status in (JobStatusEnum.QUEUED, JobStatusEnum.RUNNING):
                        status = JobStatusEnum.FAILED
                        error = "Job interrupted by server restart."
                        completed_at = datetime.now(timezone.utc)

                    # Ensure output and source video paths reflect persistent files on disk
                    result = resp.result
                    if result is not None:
                        annotated_file = job_dir / "annotated.mp4"
                        if annotated_file.is_file() and annotated_file.resolve() == annotated_file:
                            result.output_video_path = str(annotated_file)
                        else:
                            result.output_video_path = None
                        source_mp4 = job_dir / "source.mp4"
                        source_avi = job_dir / "source.avi"
                        retained_src = next((path for path in (source_mp4, source_avi)
                                             if path.is_file() and path.resolve() == path), None)
                        if retained_src is not None:
                            result.source_video_path = str(retained_src)
                            result.has_source_video = True
                        else:
                            result.source_video_path = None
                            result.has_source_video = False
                        mot_file = job_dir / "predictions_mot.txt"
                        result.has_mot_predictions = bool(
                            getattr(result, "mot_predictions", None) or mot_file.is_file()
                        )

                    record = JobRecord(
                        job_id=resp.job_id,
                        status=status,
                        created_at=resp.created_at,
                        source_filename=resp.source_filename,
                        counting_mode=resp.counting_mode,
                        started_at=resp.started_at,
                        completed_at=completed_at,
                        error=error,
                        result=result,
                    )
                    self._jobs[resp.job_id] = record
                    if status != resp.status:
                        self._persist_job(record)
                except Exception as exc:
                    logger.warning("job_recovery_failed type=%s", type(exc).__name__)

    @staticmethod
    def _copy_artifact(source: Path, target: Path) -> None:
        if target.resolve() != target or target.with_suffix(target.suffix + ".part").is_symlink():
            raise OSError("Linked artifact path.")
        if source.resolve() == target.resolve():
            return
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            shutil.copy2(source, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _write_artifact(target: Path, contents: str) -> None:
        temporary = target.with_suffix(target.suffix + ".part")
        if target.resolve() != target or temporary.is_symlink():
            raise OSError("Linked artifact path.")
        try:
            temporary.write_text(contents, encoding="utf-8")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    def _persist_job(self, record: JobRecord) -> bool:
        """Persist job state and output video to storage directory."""
        if self._storage_dir is None:
            return True
        try:
            job_dir = self._storage_dir.resolve() / artifact_id("job", record.job_id)
            if job_dir.resolve() != job_dir:
                return False
            job_dir.mkdir(parents=True, exist_ok=True)

            resp = record.to_response()

            # If job completed with a source input video, preserve clean source footage for interactive playback
            if (
                record.status == JobStatusEnum.COMPLETED
                and resp.result is not None
                and record.source_video_path is not None
                and record.source_video_path.is_file()
            ):
                src_orig = record.source_video_path
                suffix = src_orig.suffix.lower() or ".mp4"
                dst_src = job_dir / ("source.mp4" if suffix == ".mp4" else f"source{suffix}")
                if dst_src.resolve() != dst_src:
                    return False
                if not dst_src.exists():
                    self._copy_artifact(src_orig, dst_src)
                if dst_src.is_file():
                    resp.result.source_video_path = str(dst_src)
                    resp.result.has_source_video = True
                    record.result = resp.result

            # If job has an output video, preserve it in the job directory
            if resp.result and resp.result.output_video_path:
                src_vid = Path(resp.result.output_video_path)
                dst_vid = job_dir / "annotated.mp4"
                if dst_vid.resolve() != dst_vid:
                    return False
                if src_vid.is_file() and not dst_vid.is_file():
                    self._copy_artifact(src_vid, dst_vid)
                resp.result.output_video_path = str(dst_vid) if dst_vid.is_file() else None
                record.result = resp.result

            # Persist MOT predictions to predictions_mot.txt alongside job.json when available
            if resp.result and getattr(resp.result, "mot_predictions", None):
                mot_file = job_dir / "predictions_mot.txt"
                lines = []
                for row in sorted(
                    resp.result.mot_predictions,
                    key=lambda r: (int(r.get("frame", 0)), int(r.get("track_id", -1))),
                ):
                    lines.append(
                        f"{int(row.get('frame', 0))},{int(row.get('track_id', -1))},"
                        f"{float(row.get('x', 0.0)):.2f},{float(row.get('y', 0.0)):.2f},"
                        f"{float(row.get('w', 0.0)):.2f},{float(row.get('h', 0.0)):.2f},"
                        f"{float(row.get('conf', 0.0)):.4f},-1,-1,-1\n"
                    )
                self._write_artifact(mot_file, "".join(lines))

            self._write_artifact(job_dir / "job.json", resp.model_dump_json(indent=2))
            return True
        except Exception as exc:
            logger.warning("job_persistence_failed type=%s", type(exc).__name__)
            return False

    def delete_job(self, job_id: str) -> bool:
        """Remove a job from memory and delete its persisted disk files."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record and record.future is not None and not record.future.done():
                return False
            if self._storage_dir is not None:
                job_dir = self._storage_dir / job_id
                if job_dir.exists():
                    try:
                        if job_dir.resolve() != self._storage_dir.resolve() / job_id:
                            return False
                        shutil.rmtree(job_dir)
                    except OSError:
                        return False
            self._jobs.pop(job_id, None)
            return record is not None

    def submit_job(
        self,
        video_path: Union[str, Path],
        enable_calibration: bool = False,
        enable_density_estimation: bool = False,
        counting_mode: str = "discrete_tracking",
        task_fn: Optional[Callable[..., Any]] = None,
        temp_files: Optional[List[Union[str, Path]]] = None,
        source_filename: Optional[str] = None,
        register_owner: Optional[Callable[[str], None]] = None,
        owner: str | None = None,
        idempotency: tuple[str, str] | None = None,
    ) -> JobResponse:
        """Create and enqueue a new inference job.

        Args:
            video_path: Path to the input video file.
            enable_calibration: Flag indicating whether ground-plane calibration is enabled.
            enable_density_estimation: Flag indicating whether continuous density estimation is enabled.
            counting_mode: Counting strategy ('discrete_tracking', 'standalone_density', or 'hybrid').
            task_fn: Optional custom callable to execute in background thread. If None,
                defaults to InferenceService.run_inference.
            temp_files: Optional list of temporary file paths to track and clean up
                when the job finishes or is cancelled.

        Returns:
            JobResponse with initial status 'queued' and unique job_id.
        """
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        video_path_obj = Path(video_path)

        temp_root = Path(tempfile.gettempdir()).resolve()
        try:
            in_temp_dir = video_path_obj.resolve().is_relative_to(temp_root)
        except (OSError, ValueError):
            in_temp_dir = False

        normalized_path = str(video_path_obj).replace("\\", "/").lower()
        tracked_files: List[Path] = []
        if temp_files is not None:
            tracked_files = [Path(f) for f in temp_files]
        elif video_path_obj.exists() and (
            in_temp_dir
            or "/tmp/" in normalized_path
            or "temp" in normalized_path
            or "upload" in normalized_path
        ):
            tracked_files = [video_path_obj]

        with self._lock:
            scope = (owner, idempotency[0]) if owner and idempotency else None
            if scope is not None and scope in self._submissions:
                original_id, fingerprint = self._submissions[scope]
                record = self._jobs.get(original_id)
                if fingerprint != idempotency[1] or record is None:
                    raise SubmissionConflict("Idempotency key is already associated with another submission.")
                for path in tracked_files:
                    path.unlink(missing_ok=True)
                return record.to_response()
            if owner is not None:
                outstanding = sum(
                    record.owner == owner and record.future is not None and not record.future.done()
                    for record in self._jobs.values()
                )
                if len(self._pending) >= 8 or outstanding >= 3:
                    raise OverflowError("Offline queue capacity reached.")
                check_storage((len(self._pending) + 1) * 600 * 1024**2)
                if not inference_admission.acquire_offline():
                    raise SubmissionConflict("Stop live monitoring before submitting an offline job.")
            try:
                if register_owner is not None:
                    register_owner(job_id)
                return self._enqueue(job_id, now, video_path_obj, tracked_files, source_filename, owner,
                                     counting_mode, enable_calibration, enable_density_estimation, task_fn,
                                     scope, idempotency)
            except Exception:
                if owner is not None:
                    inference_admission.release_offline()
                raise

    def _enqueue(
        self, job_id: str, now: datetime, video_path: Path, tracked_files: list[Path], source_filename: str | None,
        owner: str | None, counting_mode: str, enable_calibration: bool, enable_density_estimation: bool,
        task_fn: Callable[..., Any] | None, scope: tuple[str, str] | None, idempotency: tuple[str, str] | None,
    ) -> JobResponse:
        record = JobRecord(
            job_id=job_id,
            status=JobStatusEnum.QUEUED,
            created_at=now,
            source_filename=source_filename or video_path.name,
            counting_mode=counting_mode,
            temp_files=tracked_files,
            source_video_path=video_path,
            owner=owner,
        )
        self._jobs[job_id] = record
        if not self._persist_job(record):
            self._jobs.pop(job_id, None)
            raise StorageLimitError("Job metadata could not be written.")

        # Target function to run in background worker
        target = task_fn or self._get_default_task_fn()

        future = self._executor.submit(
            self._worker_wrapper,
            job_id=job_id,
            target=target,
            video_path=str(video_path),
            enable_calibration=enable_calibration,
            enable_density_estimation=enable_density_estimation,
            counting_mode=counting_mode,
            cancel_event=record.cancel_event,
        )
        record.future = future
        self._pending.add(future)
        future.add_done_callback(lambda completed: self._release_pending(completed, owner is not None))
        if scope is not None and idempotency is not None:
            self._submissions[scope] = (job_id, idempotency[1])
            if len(self._submissions) > 1024:
                del self._submissions[next(iter(self._submissions))]
        return record.to_response()

    def _release_pending(self, future: concurrent.futures.Future[Any], admitted: bool) -> None:
        with self._lock:
            self._pending.discard(future)
            if admitted:
                inference_admission.release_offline()

    def _get_default_task_fn(self) -> Callable[..., Any]:
        """Resolve default inference service worker callable."""
        if self._inference_service is not None:
            return self._inference_service.run_inference
        from crowdflow_dna.api.services.inference_service import get_inference_service

        return get_inference_service().run_inference

    def _worker_wrapper(
        self,
        job_id: str,
        target: Callable[..., Any],
        video_path: str,
        enable_calibration: bool,
        enable_density_estimation: bool,
        cancel_event: threading.Event,
        counting_mode: str = "discrete_tracking",
    ) -> None:
        """Background worker execution wrapper with lifecycle and error handling."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            if record.status == JobStatusEnum.CANCELLED or cancel_event.is_set():
                logger.info("Job %s was cancelled before worker started.", job_id)
                self._cleanup_temp_files_locked(record)
                self._persist_job(record)
                return
            record.status = JobStatusEnum.RUNNING
            record.started_at = datetime.now(timezone.utc)
            self._persist_job(record)

        temporary_video: Path | None = None
        try:
            target_kwargs: Dict[str, Any] = {
                "job_id": job_id,
                "video_path": video_path,
                "enable_calibration": enable_calibration,
                "cancel_event": cancel_event,
            }
            underlying = getattr(target, "side_effect", None) or target
            try:
                sig = inspect.signature(underlying)
                params = sig.parameters
                has_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                if enable_density_estimation and (
                    "enable_density_estimation" in params or has_kwargs
                ):
                    target_kwargs["enable_density_estimation"] = enable_density_estimation
                if "counting_mode" in params or has_kwargs:
                    target_kwargs["counting_mode"] = counting_mode
            except (ValueError, TypeError):
                if enable_density_estimation:
                    target_kwargs["enable_density_estimation"] = enable_density_estimation
                target_kwargs["counting_mode"] = counting_mode

            result = target(**target_kwargs)
            if isinstance(result, InferenceResultDTO) and result.output_video_path:
                candidate = Path(result.output_video_path)
                generated = Path(tempfile.gettempdir()).resolve() / "crowddna_outputs"
                if (candidate.resolve().parent == generated and not candidate.is_symlink()
                        and candidate.name.startswith(f"output_{os.getpid()}_") and candidate.suffix == ".mp4"):
                    temporary_video = candidate

            with self._lock:
                record = self._jobs.get(job_id)
                if record is not None and record.status == JobStatusEnum.RUNNING:
                    if cancel_event.is_set():
                        record.status = JobStatusEnum.CANCELLED
                        record.completed_at = datetime.now(timezone.utc)
                    elif record.owner is not None and not isinstance(result, InferenceResultDTO):
                        record.status = JobStatusEnum.FAILED
                        record.completed_at = datetime.now(timezone.utc)
                        record.error = "Inference returned no result."
                    else:
                        record.status = JobStatusEnum.COMPLETED
                        record.completed_at = datetime.now(timezone.utc)
                        if isinstance(result, InferenceResultDTO):
                            record.result = result
                    if not self._persist_job(record) and record.status == JobStatusEnum.COMPLETED:
                        record.status = JobStatusEnum.FAILED
                        record.result = None
                        record.error = "Could not persist the completed job."
                        self._persist_job(record)

        except Exception as exc:
            with self._lock:
                record = self._jobs.get(job_id)
                if record is not None and record.status != JobStatusEnum.CANCELLED:
                    if cancel_event.is_set():
                        record.status = JobStatusEnum.CANCELLED
                        record.completed_at = datetime.now(timezone.utc)
                    else:
                        record.status = JobStatusEnum.FAILED
                        record.completed_at = datetime.now(timezone.utc)
                        record.error = f"Processing failed ({type(exc).__name__})." if record.owner else str(exc)
                    self._persist_job(record)
            logger.warning("job_failed id=%s type=%s", job_id, type(exc).__name__)

        finally:
            with self._lock:
                record = self._jobs.get(job_id)
                if record is not None:
                    record.preview = None
            self.cleanup_temp_files(job_id)
            if temporary_video is not None and self._storage_dir is not None:
                try:
                    temporary_video.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("temporary_video_cleanup_failed type=%s", type(exc).__name__)

    def publish_preview(self, job_id: str, preview: dict[str, Any]) -> None:
        """Replace the latest in-memory preview for a running job."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record and record.status == JobStatusEnum.RUNNING and not record.cancel_event.is_set():
                record.preview = preview

    def get_preview(self, job_id: str, after: int) -> dict[str, Any] | None:
        """Read a newer preview if the job is still running."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise JobNotFoundError(job_id)
            preview = record.preview
            if record.status == JobStatusEnum.RUNNING and preview and preview["sequence"] > after:
                return preview
            return None

    def get_job(self, job_id: str) -> Optional[JobResponse]:
        """Retrieve details of a job by ID.

        Args:
            job_id: Unique UUID string identifying the job.

        Returns:
            JobResponse if found, None otherwise.
        """
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return record.to_response()

    def cancel_job(self, job_id: str) -> Optional[JobResponse]:
        """Cancel a queued or running job.

        Args:
            job_id: Unique UUID string identifying the job.

        Returns:
            JobResponse with status CANCELLED, or None if the job is not found.

        Raises:
            InvalidJobStateError: If the job has already reached COMPLETED or FAILED state.
        """
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None

            if record.status in (JobStatusEnum.COMPLETED, JobStatusEnum.FAILED):
                raise InvalidJobStateError(
                    f"Cannot cancel job '{job_id}' with terminal status '{record.status.value}'."
                )

            if record.status == JobStatusEnum.CANCELLED:
                return record.to_response()

            was_running = record.status == JobStatusEnum.RUNNING

            # Attempt cancelling future if it hasn't started yet
            if record.future is not None and not record.future.running():
                record.future.cancel()

            record.cancel_event.set()
            record.status = JobStatusEnum.CANCELLED
            record.completed_at = datetime.now(timezone.utc)
            if not was_running:
                self._cleanup_temp_files_locked(record)
            self._persist_job(record)
            return record.to_response()

    def mark_running(self, job_id: str) -> None:
        """Mark a job as RUNNING and record the start timestamp."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None and record.status == JobStatusEnum.QUEUED:
                record.status = JobStatusEnum.RUNNING
                record.started_at = datetime.now(timezone.utc)
                self._persist_job(record)

    def mark_completed(
        self, job_id: str, result: Optional[InferenceResultDTO] = None
    ) -> None:
        """Mark a job as COMPLETED and attach result data."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None and record.status != JobStatusEnum.CANCELLED:
                record.status = JobStatusEnum.COMPLETED
                record.completed_at = datetime.now(timezone.utc)
                if result is not None:
                    record.result = result
                self._persist_job(record)

    def mark_failed(self, job_id: str, error: str) -> None:
        """Mark a job as FAILED and record error message."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None and record.status != JobStatusEnum.CANCELLED:
                record.status = JobStatusEnum.FAILED
                record.completed_at = datetime.now(timezone.utc)
                record.error = error
                self._persist_job(record)

    def mark_cancelled(self, job_id: str) -> None:
        """Mark a job as CANCELLED."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                record.cancel_event.set()
                record.status = JobStatusEnum.CANCELLED
                record.completed_at = datetime.now(timezone.utc)
                self._persist_job(record)

    def is_cancelled(self, job_id: str) -> bool:
        """Check whether a job has been requested to cancel."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return False
            return (
                record.cancel_event.is_set() or record.status == JobStatusEnum.CANCELLED
            )

    def register_temp_file(self, job_id: str, file_path: Union[str, Path]) -> None:
        """Register a temporary file to be cleaned up when the job finishes."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                record.temp_files.append(Path(file_path))

    def cleanup_temp_files(self, job_id: str) -> None:
        """Delete all temporary files associated with the job."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            self._cleanup_temp_files_locked(record)

    def _cleanup_temp_files_locked(self, record: JobRecord) -> None:
        """Unlink files safely under lock."""
        remaining: List[Path] = []
        for path in record.temp_files:
            try:
                if path.exists():
                    path.unlink(missing_ok=True)
                    logger.debug("Cleaned up temporary file: %s", path)
            except OSError as exc:
                logger.warning("temporary_file_cleanup_failed type=%s", type(exc).__name__)
                remaining.append(path)
        record.temp_files = remaining

    def list_jobs(self, summary: bool = False, visible: set[str] | None = None) -> List[JobResponse]:
        """List all current jobs in memory, sorted by created_at descending."""
        with self._lock:
            jobs = [record.to_response(summary=summary) for key, record in self._jobs.items()
                    if visible is None or key in visible]
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs

    def queue_status(self) -> dict[str, int]:
        """Report aggregate queue and terminal-state counts."""
        with self._lock:
            counts = {status.value: 0 for status in JobStatusEnum}
            for record in self._jobs.values():
                counts[record.status.value] += 1
            return {**counts, "pending": len(self._pending), "capacity": 8}

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the background thread pool executor."""
        with self._lock:
            for record in self._jobs.values():
                if record.status in (JobStatusEnum.QUEUED, JobStatusEnum.RUNNING):
                    record.cancel_event.set()
                    if record.future is not None and not record.future.running():
                        record.future.cancel()
                    was_running = record.status == JobStatusEnum.RUNNING
                    record.status = JobStatusEnum.CANCELLED
                    record.completed_at = datetime.now(timezone.utc)
                    if not was_running:
                        self._cleanup_temp_files_locked(record)
                    self._persist_job(record)
        self._executor.shutdown(wait=wait)


_job_manager: Optional[JobManager] = None
_job_manager_lock = threading.Lock()


def get_job_manager() -> JobManager:
    """Return the singleton instance of JobManager with persistent disk backing."""
    global _job_manager
    with _job_manager_lock:
        if _job_manager is None:
            jobs_dir = os.environ.get("CROWDDNA_JOBS_DIR", "data/jobs")
            # Ultralytics 8.1.29 resets a process-wide track ID counter.
            _job_manager = JobManager(max_workers=1, storage_dir=Path(jobs_dir))
        return _job_manager


def set_job_manager(manager: Optional[JobManager]) -> None:
    """Set the singleton JobManager instance (used for testing and dependency injection)."""
    global _job_manager
    with _job_manager_lock:
        _job_manager = manager


def reset_job_manager() -> None:
    """Reset the JobManager singleton instance and shut down existing pool."""
    global _job_manager
    with _job_manager_lock:
        if _job_manager is not None:
            _job_manager.shutdown(wait=False)
            _job_manager = None


def stop_offline_jobs() -> None:
    """Cancel outstanding offline workers and give their subprocess guards time to drain."""
    global _job_manager
    with _job_manager_lock:
        manager, _job_manager = _job_manager, None
    if manager is not None:
        manager.shutdown(wait=False)
        with manager._lock:
            pending = tuple(manager._pending)
        concurrent.futures.wait(pending, timeout=10)
