"""Reproducible, bounded representations of one owned investigation window."""

from collections.abc import Iterator, Mapping
import csv
import io
import json
from textwrap import wrap
from typing import Any

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from crowdflow_dna.alerts.store import safe_csv_cell
from crowdflow_dna.intelligence.pdf_report import _draw_header


def _rows(bundle: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    detail = bundle["evidence"]
    yield "window", bundle["window"]
    yield "artifact", detail["artifact"]
    yield "media", detail["media"]
    yield "comparison", detail["comparison"] or {"available": False}
    yield "linked_evidence", detail["linked_evidence"]
    for annotation in bundle["annotations"]:
        yield annotation["kind"], annotation
    for section, label in (("events", "event"), ("geometry_revisions", "geometry_revision"),
                           ("gate_revisions", "gate_revision"), ("timeline", "observation")):
        for row in detail.get(section, []):
            yield label, row
    for limitation in detail["limitations"]:
        yield "limitation", {"text": limitation}


def investigation_csv(bundle: Mapping[str, Any]) -> str:
    """Write all bounded evidence rows with searchable source clocks and safe cells."""
    handle = io.StringIO(newline="")
    writer = csv.writer(handle)
    writer.writerow(("record_type", "artifact_kind", "artifact_id", "source_time_s", "media_time_s", "occurred_at",
                     "source_frame_index", "epoch", "occupancy", "geometry_revision", "gate_revision", "provenance",
                     "text", "record_json"))
    descriptor = bundle["window"]
    for kind, row in _rows(bundle):
        anchor = row.get("anchor") or {}
        offset = anchor.get("media_us")
        values = (kind, descriptor["artifact_kind"], descriptor["artifact_id"],
                  row.get("source_time_s", anchor.get("source_timestamp_s")),
                  row.get("media_time_s", offset / 1_000_000 if offset is not None else None), row.get("occurred_at"),
                  row.get("source_frame_index", anchor.get("source_frame_index")), row.get("epoch", anchor.get("epoch")),
                  row.get("occupancy"), row.get("geometry_revision"), row.get("gate_revision"),
                  row.get("provenance", anchor.get("provenance")), row.get("text", row.get("title")),
                  json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
        writer.writerow([safe_csv_cell(value) if isinstance(value, str) else value for value in values])
    return handle.getvalue()


def _pdf_lines(bundle: Mapping[str, Any]) -> Iterator[str]:
    detail = bundle["evidence"]
    media = detail["media"]
    window = bundle["window"]
    yield f"Requested from {window['start_s']} s on the source clock · {len(detail['timeline'])} returned observations"
    yield f"Source clock provenance · {window['source_clock']}"
    yield f"Retained media {media['state']} · mapping {media['mapping_state']}"
    yield "Source and recording clocks are distinct. Blank fields indicate unavailable evidence."
    yield "Linked experimental predictions are separate from observed measurements."
    if window["has_more"]:
        yield f"Evidence window continues from {window['next_start_s']} s."
    yield ""
    for kind, row in _rows(bundle):
        if kind == "observation":
            state = 'valid' if row.get('valid') else 'invalid'
            label = ' · continuity break' if row.get('gap_before') else ''
            yield (f"Observation {_display(row, 'source_frame_index')} · source {_display(row, 'source_time_s', ' s')} · "
                   f"media {_display(row, 'media_time_s', ' s')} · epoch {_display(row, 'epoch')} · {state}{label}")
            yield (f"   Occupancy {_display(row, 'occupancy')} · geometry {_display(row, 'geometry_revision')} · "
                   f"gate revision {_display(row, 'gate_revision')}")
        elif kind in {"note", "bookmark"}:
            anchor = row.get("anchor") or {}
            suffix = (f" · source {anchor['source_timestamp_s']} s ({anchor['provenance']})"
                      if anchor else "")
            yield f"{kind.title()} · {row['created_by']} · v{row['version']}{suffix}"
            yield from wrap(row['text'], width=98, replace_whitespace=True)
        elif kind == "event":
            yield (f"Event · {row.get('title', row.get('kind', 'available event'))} · "
                   f"source {_display(row, 'source_time_s', ' s')}")
        elif kind == "geometry_revision":
            state = 'unavailable' if row.get('unavailable') else f"{len(row.get('shapes', []))} saved shapes"
            yield f"Historical geometry revision {row.get('revision')} · {state}"
        elif kind == "gate_revision":
            state = 'unavailable' if row.get('unavailable') else 'retained'
            yield f"Historical gate revision {row.get('gate_revision')} · geometry {row.get('revision')} · {state}"
        elif kind == "limitation":
            yield from wrap(row["text"], width=98)
    yield ""
    yield "Use JSON or CSV for full structured evidence, exact geometry coordinates and evidence links."


def _display(row: Mapping[str, Any], field: str, suffix: str = "") -> str:
    value = row.get(field)
    return f"{value}{suffix}" if value is not None else "unavailable"


def investigation_pdf(bundle: Mapping[str, Any]) -> bytes:
    """Render a readable bounded window with the existing CrowdDNA report style."""
    buffer = io.BytesIO()
    window = bundle["window"]
    lines = [segment for line in _pdf_lines(bundle) for segment in (wrap(line, width=98) or [""])]
    max_lines = 520
    if len(lines) > max_lines:
        lines = [*lines[:max_lines], "This PDF view is abbreviated. JSON and CSV contain the full window."]
    with PdfPages(buffer, metadata={"Title": "CrowdDNA Investigation Evidence", "CreationDate": None, "ModDate": None}) as pdf:
        for offset in range(0, len(lines), 47):
            fig = Figure(figsize=(8.27, 11.69))
            _draw_header(fig, "CrowdDNA Investigation Evidence", f"{window['artifact_kind']} · {window['artifact_id']}",
                         offset // 47 + 1)
            for index, line in enumerate(lines[offset:offset + 47]):
                fig.text(.052, .876 - index * .0172, line, fontsize=8.2, va="top", parse_math=False, usetex=False)
            pdf.savefig(fig)
            fig.clear()
    return buffer.getvalue()
