"""Self-contained multi-page PDF report generator for CrowdDNA M9.5."""

from __future__ import annotations

from collections import defaultdict
import io
import math
from pathlib import Path
import textwrap
import threading
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from crowdflow_dna.intelligence.schemas import CombinedDiagnosticReport

# Bound concurrent Matplotlib rasterization/PDF compilation to keep memory predictable under parallel requests.
_PDF_SEMAPHORE = threading.BoundedSemaphore(2)
_MAX_CHART_POINTS = 2500
_PDF_DECODER_THREADS = 4
_PDF_LINEAR_SEEK_LIMIT = 64


def _wrap(text: str, width: int = 104) -> str:
    lines: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        wrapped = textwrap.wrap(paragraph, width=width) or [""]
        lines.extend(wrapped)
    return "\n".join(lines)


def _stride_rows(rows: Sequence[Mapping[str, Any]], max_points: int = _MAX_CHART_POINTS) -> tuple[list[Mapping[str, Any]], bool]:
    if len(rows) <= max_points:
        return list(rows), False
    step = max(1, math.ceil(len(rows) / max_points))
    sampled = [rows[i] for i in range(0, len(rows), step)]
    if sampled[-1] is not rows[-1]:
        sampled.append(rows[-1])
    return sampled, True


def _draw_header(fig: Figure, title: str, subtitle: str, page_num: int) -> None:
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.04, 0.905, 0.92, 0.065])
    ax.set_axis_off()
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes, color="#0B0F1A"))
    ax.add_patch(Rectangle((0.0, 0.0), 0.012, 1.0, transform=ax.transAxes, color="#F59E0B"))
    ax.text(0.025, 0.62, title[:88], transform=ax.transAxes, color="#FFFFFF", fontsize=11.5, fontweight="bold", va="center")
    ax.text(0.025, 0.24, subtitle[:105], transform=ax.transAxes, color="#CBD5E1", fontsize=8.3, va="center")
    ax.text(0.985, 0.5, f"Page {page_num}", transform=ax.transAxes, color="#F59E0B", fontsize=8.5, fontweight="bold", ha="right", va="center")


def _index_mot_by_frame(mot_rows: Sequence[Mapping[str, Any]]) -> dict[int, list[tuple[int, int, int, int]]]:
    indexed: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for row in mot_rows:
        try:
            f = int(float(row.get("frame", -1)))
            if f < 0:
                continue
            indexed[f].append((
                int(round(float(row.get("x", 0.0)))),
                int(round(float(row.get("y", 0.0)))),
                int(round(float(row.get("w", 0.0)))),
                int(round(float(row.get("h", 0.0)))),
            ))
        except (TypeError, ValueError):
            continue
    return indexed


def _extract_thumbnail(
    sample_index: int,
    frame_index_1based: int,
    capture: Any,
    is_annotated_stream: bool,
    mot_by_frame: Mapping[int, list[tuple[int, int, int, int]]],
    live_jpg_dir: Path | None,
) -> np.ndarray | None:
    if live_jpg_dir is not None and live_jpg_dir.is_dir() and not live_jpg_dir.is_symlink():
        base = live_jpg_dir.resolve()
        for name in (f"{sample_index + 1:08d}.jpg", f"{frame_index_1based:08d}.jpg", f"{frame_index_1based}.jpg"):
            candidate = (base / name).resolve()
            if candidate.parent == base and candidate.is_file() and not candidate.is_symlink():
                try:
                    from PIL import Image

                    with Image.open(candidate) as im:
                        return np.asarray(im.convert("RGB"))
                except Exception:
                    pass
    if capture is None:
        return None
    try:
        import cv2

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_pos = (
            max(0, sample_index)
            if (is_annotated_stream or (0 < total_frames < frame_index_1based))
            else max(0, frame_index_1based - 1)
        )
        position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        gap = target_pos - position
        if 0 < gap <= _PDF_LINEAR_SEEK_LIMIT:
            if not all(capture.grab() for _ in range(gap)):
                capture.set(cv2.CAP_PROP_POS_FRAMES, target_pos)
        elif gap != 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, target_pos)
        ok, bgr = capture.read()
        if not ok or bgr is None:
            return None
        if not is_annotated_stream:
            for x, y, w, h in mot_by_frame.get(frame_index_1based, ()):
                cv2.rectangle(bgr, (x, y), (x + w, y + h), (15, 174, 254), 2)
        # The evidence panel is about 400 pixels wide at its output DPI.
        if bgr.shape[1] > 480:
            scale = 480 / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def _page_executive(pdf: PdfPages, report: CombinedDiagnosticReport) -> None:
    fig = Figure(figsize=(8.27, 11.69), dpi=150)
    src_name = Path(str(report.source_metadata.get("source_filename") or report.source_metadata.get("source_id") or report.artifact_id)).name
    _draw_header(
        fig,
        f"CrowdDNA Diagnostic Intelligence Report • {src_name}",
        f"Artifact: {report.artifact_id} | Type: {report.source_type} | Generated: {report.generated_at[:19].replace('T', ' ')} UTC",
        1,
    )
    ax = fig.add_axes([0.05, 0.04, 0.90, 0.845])
    ax.set_axis_off()
    y = 0.988

    def block(heading: str, body: str, color: str = "#0F172A", bg: str | None = None, wrap_w: int = 104) -> None:
        nonlocal y
        wrapped = _wrap(body, wrap_w)
        lines = wrapped.count("\n") + 1
        height = 0.021 + lines * 0.0142
        if y - height < 0.015:
            # Trim overflow cleanly so blocks never collide with page bottom margin
            max_lines = max(2, int((y - 0.04) / 0.0142))
            split = wrapped.splitlines()[:max_lines]
            if len(wrapped.splitlines()) > max_lines:
                split[-1] = split[-1][: max(10, wrap_w - 4)] + " ..."
            wrapped = "\n".join(split)
            lines = len(split)
            height = 0.021 + lines * 0.0142
        if bg:
            ax.add_patch(Rectangle((0.0, y - height), 1.0, height + 0.006, transform=ax.transAxes, facecolor=bg, edgecolor="#E2E8F0", linewidth=0.7))
        ax.text(0.012, y - 0.005, heading, transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=color, va="top")
        ax.text(0.012, y - 0.023, wrapped, transform=ax.transAxes, fontsize=7.9, color="#1E293B", va="top", family="DejaVu Sans")
        y -= height + 0.015

    q = report.quantitative_findings
    cfg = report.analysis_configuration
    src = report.source_metadata
    meta_line = (
        f"Resolution: {src.get('width', '?')}x{src.get('height', '?')} | Source FPS: {src.get('fps', '?')} | "
        f"Sample Rate: every {src.get('sample_rate', 1)} frame(s) | Analyzed Samples: {q.analyzed_frames} | "
        f"Mode: {q.counting_mode} | Regime: {q.calibration_mode} | Detector: {cfg.get('detector_model', 'yolov8s.pt')}"
    )
    block("Source & Configuration Provenance", meta_line, bg="#F8FAFC")
    block("Executive Summary", report.executive_summary, bg="#FFFBEB")

    kpis = [
        f"Simultaneous Headcount: mean {q.mean_selected_headcount:.1f} | peak {q.peak_selected_headcount} (frame #{q.peak_selected_frame or '—'} @ {q.peak_selected_s if q.peak_selected_s is not None else '—'}s)",
        f"Raw YOLO Boxes: mean {q.mean_raw_detections if q.mean_raw_detections is not None else '—'} | peak {q.peak_raw_detections if q.peak_raw_detections is not None else '—'}   |   Active Tracks: mean {q.mean_active_tracks if q.mean_active_tracks is not None else '—'} | peak {q.peak_active_tracks if q.peak_active_tracks is not None else '—'}",
        f"Cumulative Unique Track IDs: {q.cumulative_unique_identities if q.cumulative_unique_identities is not None else 'N/A'}   |   CSRNet Density Integral: mean {q.mean_density_map_count if q.mean_density_map_count is not None else 'N/A'} | peak {q.peak_density_map_count if q.peak_density_map_count is not None else 'N/A'}",
        f"Box Union Coverage: mean {q.mean_union_coverage_pct if q.mean_union_coverage_pct is not None else 'N/A'}% | peak {q.peak_union_coverage_pct if q.peak_union_coverage_pct is not None else 'N/A'}%   |   Slow Fraction (<5 px/s): mean {q.mean_stagnant_pct if q.mean_stagnant_pct is not None else 'N/A'}% | peak {q.peak_stagnant_pct if q.peak_stagnant_pct is not None else 'N/A'}%",
        f"Flow Order Parameter: mean {q.mean_flow_order if q.mean_flow_order is not None else 'N/A'} | min {q.min_flow_order if q.min_flow_order is not None else 'N/A'}   |   Sampling Gaps: {q.sampling_gaps} | Insufficient/Warmup Samples: {q.insufficient_frames}",
        q.note_occupancy_vs_unique,
    ]
    block("Key Quantitative Findings", "\n".join(f"• {line}" for line in kpis), bg="#F8FAFC")

    block("Chronological Behavioural Analysis", "\n".join(f"• {line}" for line in report.chronological_narrative[:3]))

    if report.significant_intervals:
        ep_lines = [
            f"• [{ep.episode_id}] {ep.indicator_name} ({ep.peak_state}): {ep.onset_s:.1f}s–{ep.end_s:.1f}s ({ep.duration_s:.1f}s, {ep.supporting_observations} obs, peak {ep.peak_value} {ep.unit}) — {ep.validation_status}"
            for ep in report.significant_intervals[:5]
        ]
        if len(report.significant_intervals) > 5:
            ep_lines.append(f"• ... plus {len(report.significant_intervals) - 5} additional lower-priority interval(s) recorded in JSON report.")
    else:
        ep_lines = ["• No sustained elevated indicator episodes observed across the analyzed window."]
    block("Significant Observation Intervals", "\n".join(ep_lines), bg="#F8FAFC")

    rec_text = "\n".join(f"• {r}" for r in report.investigation_recommendations[:3])
    hyp_text = "\n".join(f"◦ {p}" for p in report.possible_explanations[:2])
    block("Investigation Recommendations & Possible Hypotheses", f"{rec_text}\n{hyp_text}".strip())
    block("Epistemic Notice & Core Limitations", report.epistemic_notice + "\n" + "\n".join(f"• {lim}" for lim in report.reliability_and_limitations[:3]), color="#92400E", bg="#FEF3C7")

    pdf.savefig(fig)


def _page_charts_and_spatial(
    pdf: PdfPages,
    report: CombinedDiagnosticReport,
    timeline_rows: Sequence[Mapping[str, Any]],
) -> None:
    fig = Figure(figsize=(8.27, 11.69), dpi=150)
    plotted_rows, was_strided = _stride_rows(timeline_rows)
    gap_label = "Downsampled plot (>2500 pts); exact KPIs on Page 1" if was_strided else "Warmup/missing observations omitted as gaps"
    _draw_header(fig, "CrowdDNA Quantitative Trends & Spatial Flow Analysis", f"Artifact: {report.artifact_id} | {gap_label}", 2)

    times = [float(r.get("timestamp_s") if r.get("timestamp_s") is not None else idx) for idx, r in enumerate(plotted_rows)]
    sel_cnt = [float(r.get("density_assisted_count") if r.get("density_assisted_count") is not None else (r.get("estimated_count") if r.get("estimated_count") is not None else (r.get("density_map_count") if report.quantitative_findings.counting_mode == "standalone_density" and r.get("density_map_count") is not None else (r.get("active_tracks") or r.get("pedestrian_count") or 0)))) for r in plotted_rows]
    tracks = [float(r["active_tracks"]) if r.get("active_tracks") is not None else math.nan for r in plotted_rows]
    dmap = [float(r["density_map_count"]) if r.get("density_map_count") is not None else math.nan for r in plotted_rows]

    ax1 = fig.add_axes([0.09, 0.65, 0.86, 0.21])
    if times:
        ax1.plot(times, sel_cnt, label="Selected Headcount", color="#0F172A", linewidth=1.8)
        if any(not math.isnan(v) for v in tracks):
            ax1.plot(times, tracks, label="Active Tracks", color="#2563EB", linewidth=1.1, linestyle="--")
        if any(not math.isnan(v) for v in dmap):
            ax1.plot(times, dmap, label="CSRNet Density Map", color="#D97706", linewidth=1.1, alpha=0.85)
        for ep in report.significant_intervals[:3]:
            ax1.axvspan(ep.onset_s, max(ep.onset_s + 0.1, ep.end_s), color="#FEF3C7", alpha=0.6)
    ax1.set_title("Estimated Crowd Count Over Time (Simultaneous Frame Occupancy)", fontsize=9.5, fontweight="bold", loc="left")
    ax1.set_ylabel("Pedestrians", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.5)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="upper right", fontsize=7.5)
    ax1.tick_params(labelsize=7.5)

    cov: list[float] = []
    for r in plotted_rows:
        regs = r.get("regions") or r.get("region_measurements") or []
        val = (regs[0].get("bbox_union_coverage_proxy") if regs else None)
        if val is None:
            val = r.get("bbox_coverage_proxy")
        cov.append(float(val) * 100.0 if val is not None else math.nan)

    stag = [
        (
            float((r.get("window") or {}).get("mean_stagnant_ratio") if (r.get("window") or {}).get("mean_stagnant_ratio") is not None else r["stagnant_ratio"]) * 100.0
            if ((r.get("window") or {}).get("mean_stagnant_ratio") is not None or r.get("stagnant_ratio") is not None)
            else math.nan
        )
        for r in plotted_rows
    ]
    cflow = [
        (
            float((r.get("window") or {}).get("mean_counterflow_ratio") if (r.get("window") or {}).get("mean_counterflow_ratio") is not None else r["counterflow_ratio"]) * 100.0
            if ((r.get("window") or {}).get("mean_counterflow_ratio") is not None or r.get("counterflow_ratio") is not None)
            else math.nan
        )
        for r in plotted_rows
    ]
    ax2 = fig.add_axes([0.09, 0.39, 0.86, 0.20])
    if times:
        if any(not math.isnan(v) for v in cov):
            ax2.plot(times, cov, label="Union Box Coverage (%)", color="#059669", linewidth=1.5)
        if any(not math.isnan(v) for v in stag):
            ax2.plot(times, stag, label="Slow / Stationary (%)", color="#DC2626", linewidth=1.3)
        if any(not math.isnan(v) for v in cflow):
            ax2.plot(times, cflow, label="Opposing Flow (%)", color="#7C3AED", linewidth=1.2)
    ax2.set_title("Spatial Coverage, Stagnation & Opposing Flow (Image-Space Proxies; Warmup/Gaps Omitted)", fontsize=9.5, fontweight="bold", loc="left")
    ax2.set_xlabel("Time (seconds)", fontsize=8.5)
    ax2.set_ylabel("Percent (%)", fontsize=8.5)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.5)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc="upper right", fontsize=7.5)
    ax2.tick_params(labelsize=7.5)

    spatial = report.spatial_findings
    ax3 = fig.add_axes([0.08, 0.08, 0.41, 0.23])
    if spatial.cells and spatial.grid_rows > 0 and spatial.grid_cols > 0:
        grid = np.zeros((spatial.grid_rows, spatial.grid_cols), dtype=float)
        u_vec = np.zeros_like(grid)
        v_vec = np.zeros_like(grid)
        for cell in spatial.cells:
            grid[cell.row, cell.col] = cell.mean_occupancy
            if cell.mean_dx_px_s is not None and cell.mean_dy_px_s is not None:
                u_vec[cell.row, cell.col] = cell.mean_dx_px_s
                v_vec[cell.row, cell.col] = -cell.mean_dy_px_s
        im = ax3.imshow(grid, cmap="YlOrRd", aspect="auto")
        xs, ys = np.meshgrid(np.arange(spatial.grid_cols), np.arange(spatial.grid_rows))
        if np.any(u_vec != 0) or np.any(v_vec != 0):
            ax3.quiver(xs, ys, u_vec, v_vec, color="#0F172A", scale_units="xy", angles="xy", width=0.008)
        fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label="Mean tracks/frame")
        ax3.set_title("Spatial Concentration & Flow Vectors", fontsize=9.0, fontweight="bold", loc="left")
        ax3.set_xticks(range(spatial.grid_cols))
        ax3.set_yticks(range(spatial.grid_rows))
        ax3.tick_params(labelsize=7)
    else:
        ax3.set_axis_off()
        ax3.text(0.0, 0.6, "Spatial grid unavailable\n(requires tracked bounding boxes).", fontsize=8.5, color="#475569")

    ax4 = fig.add_axes([0.60, 0.07, 0.36, 0.25])
    ax4.set_axis_off()
    spatial_lines = [
        "Spatial Findings:",
        *(f"• {f}" for f in spatial.findings[:3]),
        "",
        "Hotspots:",
        *(f"• {h}" for h in (spatial.hotspots[:3] or ["None highlighted"])),
        "",
        "Caveats:",
        *(f"• {lim}" for lim in spatial.limitations[:2]),
    ]
    ax4.text(0.0, 0.98, _wrap("\n".join(spatial_lines), 44), transform=ax4.transAxes, fontsize=7.5, va="top", color="#1E293B")

    pdf.savefig(fig)


def _page_evidence_and_methodology(
    pdf: PdfPages,
    report: CombinedDiagnosticReport,
    video_path: Path | None,
    mot_by_frame: Mapping[int, list[tuple[int, int, int, int]]],
    live_jpg_dir: Path | None,
) -> None:
    fig = Figure(figsize=(8.27, 11.69), dpi=150)
    _draw_header(fig, "CrowdDNA Evidence Frames & Scientific Methodology Appendix", f"Artifact: {report.artifact_id} | M5–M9 Grounded Provenance & Limitations", 3)

    evidence = report.selected_evidence_frames[:3]
    capture = None
    if evidence and video_path is not None and not video_path.is_symlink() and video_path.is_file():
        try:
            import cv2

            if hasattr(cv2, "CAP_PROP_N_THREADS"):
                capture = cv2.VideoCapture(
                    str(video_path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, _PDF_DECODER_THREADS],
                )
                if not capture.isOpened():
                    capture.release()
                    capture = None
            if capture is None:
                capture = cv2.VideoCapture(str(video_path))
        except (ImportError, OSError):
            capture = None
    annotated = bool(video_path and video_path.name.startswith(("annotated", "output_annotated")))
    try:
        thumbnails = [
            _extract_thumbnail(item.sample_index, item.source_frame_index, capture, annotated,
                               mot_by_frame, live_jpg_dir)
            for item in evidence
        ]
    finally:
        if capture is not None:
            capture.release()
    for idx, (item, img) in enumerate(zip(evidence, thumbnails, strict=True)):
        top = 0.71 - idx * 0.22
        ax_img = fig.add_axes([0.05, top, 0.32, 0.165])
        if img is not None:
            ax_img.imshow(img)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
        else:
            ax_img.set_facecolor("#F1F5F9")
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            ax_img.text(0.5, 0.5, f"Frame #{item.source_frame_index}\n({item.timestamp_s:.2f}s)\nNo source video", ha="center", va="center", fontsize=8, color="#475569")
        ax_txt = fig.add_axes([0.39, top, 0.56, 0.165])
        ax_txt.set_axis_off()
        expl = item.explanation
        txt = (
            f"{item.role} — Frame #{expl.source_frame_index} ({expl.timestamp_s:.2f}s) [{expl.temporal_sufficiency}]\n"
            f"Observation: {expl.what_happening}\n"
            f"Change: {expl.what_changed}\n"
            f"Limitations: {expl.limitations[0] if expl.limitations else 'Standard heuristic limits'}"
        )
        wrapped = "\n".join(_wrap(txt, 72).splitlines()[:10])
        ax_txt.text(0.0, 0.98, wrapped, transform=ax_txt.transAxes, fontsize=7.5, va="top", color="#0F172A")

    ax_app = fig.add_axes([0.05, 0.035, 0.90, 0.205])
    ax_app.set_axis_off()
    app_lines = [f"• {lim}" for lim in report.reliability_and_limitations[:6]]
    app_text = (
        "Methodology & Complete Reliability Limitations:\n"
        + "\n".join(app_lines)
        + "\n\nNote on Benchmark Provenance: Detection/tracking configs reflect frozen M5 parameters; behavioral indicators retain experimental/reference classification pending multi-rater human interval annotations."
    )
    app_wrapped = "\n".join(_wrap(app_text, 108).splitlines()[:13])
    ax_app.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax_app.transAxes, facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax_app.text(0.015, 0.94, app_wrapped, transform=ax_app.transAxes, fontsize=7.4, va="top", color="#1E293B")

    pdf.savefig(fig)


def _page_operations(
    pdf: PdfPages, archive: Mapping[str, Any], images: Sequence[tuple[Mapping[str, Any], bytes]],
) -> None:
    fig = Figure(figsize=(8.27, 11.69))
    _draw_header(fig, "Operational review", "Observed geometry, configured thresholds and incident evidence", 4)
    active = archive["active"]
    runs = [run for run in archive["runs"] if run["origin"] == "server"]
    incidents = archive["incidents"]
    text = [f"Active geometry revision {active['revision']} by {active['author']}. "
            f"{len(archive['revisions'])} revision(s), {len(runs)} server measurement run(s), {len(incidents)} incident(s).",
            "Latest review measurements are shown per run. Counts and dwell across reviews are not combined."]
    shapes = {rev["revision"]: {row["id"]: row for row in rev["shapes"]} for rev in archive["revisions"]}
    for run in runs[-2:]:
        text.append(f"Revision {run['revision']}, {run['first_time']:.2f}–{run['last_time']:.2f} s {run['clock']} clock")
        for row in run["metrics"][:4]:
            shape = shapes[run["revision"]][row["shape_id"]]
            if shape["kind"] == "line":
                text.append(f"{shape['name']} · crossings A to B / B to A {row['forward']}/{row['reverse']}")
            else:
                threshold = f"capacity {shape['capacity']}" if shape["capacity"] else "capacity alerts off"
                text.append(f"{shape['name']} · peak {row['peak_occupancy']}, {threshold}, "
                            f"entries/exits {row['entries']}/{row['exits']}, dwell {row['person_seconds']:.2f} person-s"
                            + (", restricted" if shape["restricted"] else ""))
    for row in incidents[-4:]:
        text.append(f"{row['time']:.2f} s, frame {row['frame']}, revision {row['revision']}, {row['shape']} — "
                    f"{row['type']} ({row['origin']}). {row['note'][:120]}")
    fig.text(0.065, 0.875, _wrap("\n".join(text), 93), va="top", fontsize=8.1, parse_math=False)
    for i, (row, blob) in enumerate(images):
        axis = fig.add_axes([0.065 + 0.46 * i, 0.065, 0.40, 0.285])
        with Image.open(io.BytesIO(blob)) as image:
            axis.imshow(np.asarray(image))
        axis.set_axis_off()
        axis.set_title(_wrap(f"{row['shape']} · frame {row['frame']} · rev {row['revision']}", 35),
                       fontsize=8, parse_math=False)
    pdf.savefig(fig)


def render_diagnostic_pdf(
    report: CombinedDiagnosticReport,
    timeline_rows: Sequence[Mapping[str, Any]],
    *,
    video_path: Path | None = None,
    mot_rows: Sequence[Mapping[str, Any]] = (),
    live_jpg_dir: Path | None = None,
    operational_images: Sequence[tuple[Mapping[str, Any], bytes]] = (),
) -> bytes:
    """Render a thread-safe, bounded multi-page diagnostic PDF report in memory."""
    mot_by_frame = _index_mot_by_frame(mot_rows)
    buffer = io.BytesIO()
    with _PDF_SEMAPHORE:
        with PdfPages(buffer) as pdf:
            _page_executive(pdf, report)
            _page_charts_and_spatial(pdf, report, timeline_rows)
            _page_evidence_and_methodology(pdf, report, video_path, mot_by_frame, live_jpg_dir)
            if report.operational_review:
                _page_operations(pdf, report.operational_review, operational_images)
            info = pdf.infodict()
            info["Title"] = f"CrowdDNA Diagnostic Report - {report.artifact_id}"
            info["Author"] = "CrowdDNA M9.5 Analytical Engine"
    return buffer.getvalue()
