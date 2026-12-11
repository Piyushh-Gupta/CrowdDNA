"""Authenticated generation and retrieval for retained report downloads."""

from sqlite3 import IntegrityError
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.generated_reports import MAX_REPORT_BYTES
from crowdflow_dna.api.jobs.manager import JobManager, get_job_manager
from crowdflow_dna.api.routes.inference import export_job_csv, export_job_json, export_job_pdf, get_job_report
from crowdflow_dna.api.routes.live import export_recording, recording_report
from crowdflow_dna.api.security import security_store

router = APIRouter(prefix="/api/reports", tags=["Generated reports"])
_MEDIA = {"pdf": "application/pdf", "csv": "text/csv", "json": "application/json", "txt": "text/plain"}


class ReportRequest(BaseModel):
    """Select a completed artifact and a report format."""

    kind: Literal["job", "live"]
    artifact: UUID
    format: Literal["pdf", "csv", "json", "txt"]


@router.get("")
def list_reports(request: Request) -> list[dict[str, str | int]]:
    """List the caller's retained generated reports."""
    return security_store().reports.list(actor(request).username)


def _render(spec: ReportRequest, request: Request, manager: JobManager) -> Response:
    if spec.format == "txt":
        report = (get_job_report(str(spec.artifact), manager) if spec.kind == "job"
                  else recording_report(spec.artifact, request))
        return Response("\n\n".join((report.executive_summary, "Limitations",
                                    "\n".join(report.reliability_and_limitations), report.epistemic_notice)))
    if spec.kind == "live":
        return export_recording(spec.artifact, spec.format, request)
    export = {"pdf": export_job_pdf, "csv": export_job_csv, "json": export_job_json}[spec.format]
    return export(str(spec.artifact), manager)


@router.post("", status_code=201)
async def generate_report(
    spec: ReportRequest, request: Request, manager: JobManager = Depends(get_job_manager),
) -> dict[str, str]:
    """Generate a snapshot and retain it against the authorized source artifact."""
    identity = actor(request)
    store = security_store()
    artifact = str(spec.artifact)
    if not await run_in_threadpool(store.permits, identity, spec.kind, artifact):
        raise HTTPException(404, "Artifact not found.")
    response = await run_in_threadpool(_render, spec, request, manager)
    if isinstance(response, StreamingResponse):
        body = bytearray()
        try:
            async for chunk in response.body_iterator:
                encoded = chunk.encode() if isinstance(chunk, str) else chunk
                if len(body) + len(encoded) > MAX_REPORT_BYTES:
                    raise HTTPException(413, "This report exceeds the generated history size limit.")
                body.extend(encoded)
        finally:
            close = getattr(response.body_iterator, "aclose", None)
            if close:
                await close()
        content = bytes(body)
    else:
        content = response.body
        if not isinstance(content, bytes):
            content = bytes(content)
    try:
        identifier = await run_in_threadpool(store.reports.save, identity.username, spec.kind, artifact,
                                             spec.format, content)
    except ValueError as exc:
        raise HTTPException(413, str(exc)) from None
    except IntegrityError:
        raise HTTPException(404, "Artifact not found.") from None
    return {"id": identifier}


@router.get("/{identifier}")
def download_report(identifier: UUID, request: Request) -> Response:
    """Download an existing report snapshot owned by the caller."""
    identity = actor(request)
    store = security_store()
    saved = store.reports.get(identity.username, str(identifier))
    if not saved:
        raise HTTPException(404, "Report not found.")
    kind, artifact, fmt, body = saved
    if not store.permits(identity, kind, artifact):
        raise HTTPException(404, "Report not found.")
    return Response(body, media_type=_MEDIA[fmt],
                    headers={"Content-Disposition": f'attachment; filename="crowddna-{identifier}.{fmt}"'})
