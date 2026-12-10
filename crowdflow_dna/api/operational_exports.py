"""Attach versioned operational evidence without changing scientific measurements."""

import csv
import io
import json
from collections.abc import Iterable
from typing import Any

from crowdflow_dna.api.security import security_store
from crowdflow_dna.intelligence.schemas import CombinedDiagnosticReport


def operational_snapshot(kind: str, artifact: str) -> dict[str, Any]:
    """Join the saved geometry, runs, and incidents for one artifact."""
    return security_store().operations.snapshot(kind, artifact)


def with_operations(report: CombinedDiagnosticReport, kind: str, artifact: str) -> CombinedDiagnosticReport:
    """Summarize review activity while keeping metrics for each run separate."""
    archive = operational_snapshot(kind, artifact)
    if not archive:
        return report
    server_runs = [run for run in archive["runs"] if run["origin"] == "server"]
    summary = (f"Operational review retained {len(archive['revisions'])} geometry revision(s), "
               f"{len(server_runs)} server measurement run(s), and {len(archive['incidents'])} incident(s).")
    if any(run["origin"] == "legacy_browser" for run in archive["runs"]):
        summary += " Legacy browser-derived rows are retained as historical evidence."
    latest = next((run for run in server_runs if run["revision"] == archive["active"]["revision"] and run["metrics"]), None)
    if latest:
        shapes = next(row["shapes"] for row in archive["revisions"] if row["revision"] == latest["revision"])
        names = {row["id"]: row for row in shapes}
        details = []
        for row in latest["metrics"][:3]:
            shape = names[row["shape_id"]]
            result = (f"{row['forward']} A to B and {row['reverse']} B to A crossings" if shape["kind"] == "line"
                      else f"peak occupancy {row['peak_occupancy']}, {row['entries']} entries, {row['exits']} exits, "
                           f"{row['person_seconds']:.2f} observed person-seconds")
            details.append(f"{shape['name']} recorded {result}.")
        summary += (f" Active revision {latest['revision']} evaluated {latest['observations']} analyzed observations. "
                    + " ".join(details))
        if latest["omitted_incidents"]:
            summary += f" Incident retention omitted {latest['omitted_incidents']} events; aggregate measures include them."
    return report.model_copy(update={"operational_review": archive, "executive_summary": report.executive_summary + " " + summary})


def evidence_images(report: CombinedDiagnosticReport, kind: str) -> list[tuple[dict[str, Any], bytes]]:
    """Load at most two retained evidence images for the PDF appendix."""
    store = security_store().operations
    rows = [row for row in report.operational_review.get("incidents", []) if row["evidence_sha256"]][-2:]
    images = []
    for row in rows:
        image = store.evidence(kind, report.artifact_id, row["id"])
        if image:
            images.append((row, image))
    return images


def operational_csv(lines: Iterable[str], archive: dict[str, Any], frame_column: str) -> Iterable[str]:
    """Append machine-readable operational columns to existing measurement rows."""
    source = csv.reader(lines)
    header = next(source, None)
    if not header or frame_column not in header:
        return
    index = header.index(frame_column)
    by_frame: dict[str, list[dict[str, Any]]] = {}
    for incident in archive["incidents"]:
        by_frame.setdefault(str(incident["frame"]), []).append(incident)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow([*header, "operational_review_json", "matched_incidents_json"])
    yield buffer.getvalue()
    first = True
    for row in source:
        if len(row) != len(header):
            continue
        buffer.seek(0)
        buffer.truncate()
        incident_rows = by_frame.get(row[index])
        writer.writerow([*row, json.dumps(archive) if first else "",
                         json.dumps(incident_rows) if incident_rows else ""])
        first = False
        yield buffer.getvalue()
    if first:
        buffer.seek(0)
        buffer.truncate()
        writer.writerow([""] * len(header) + [json.dumps(archive), ""])
        yield buffer.getvalue()
