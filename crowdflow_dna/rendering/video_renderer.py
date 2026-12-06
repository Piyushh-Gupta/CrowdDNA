"""Frame annotation module for CrowdFlow DNA.

Draws readable, semantic bounding boxes, tracking ID labels, and scene/region
overlay banners onto video frames while strictly enforcing calibration gating
and scientific boundaries (never stamping uncalibrated or scene-level risk
labels onto individual pedestrians).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from crowdflow_dna.errors import CrowdFlowError
from crowdflow_dna.schemas import PredictionScope, PredictionStatus, RiskPrediction, TrackItem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colour palettes — BGR format used by OpenCV
# ---------------------------------------------------------------------------

# Supported visualization modes for FrameAnnotator.
# "auto" preserves legacy RiskPrediction behaviour for explicit non-gated region/track
# predictions while upgrading empty/gated/scene-only frames to Track ID colours.
VISUALIZATION_MODES: Tuple[str, ...] = ("auto", "track_id", "confidence", "indicators")

# Maps explicit calibrated local RiskPrediction.label -> BGR box colour
_RISK_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "Safe":       (0, 200,   0),   # green
    "Congesting": (0, 165, 255),   # orange
    "Critical":   (0,   0, 220),   # red
}

# Deterministic 24-colour high-contrast BGR palette for individual tracking IDs
_TRACK_ID_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (113, 204,  46),  # emerald green
    (219, 152,  52),  # vivid sky blue
    ( 15, 196, 241),  # sunflower gold
    ( 60,  76, 231),  # crimson coral
    (182,  89, 155),  # amethyst violet
    (156, 188,  26),  # turquoise teal
    ( 34, 126, 230),  # carrot orange
    (255, 191,   0),  # deep cyan
    (147,  20, 255),  # hot magenta
    ( 50, 205, 154),  # yellow-green lime
    (225, 105,  65),  # royal blue
    (  0, 140, 255),  # dark amber
    (204, 209,  72),  # medium turquoise
    (130,   0,  75),  # indigo purple
    ( 92, 138, 255),  # salmon red-orange
    (127, 255,   0),  # spring green
    (255, 144,  30),  # dodger blue
    ( 32, 165, 218),  # goldenrod
    (214, 112, 218),  # orchid pink
    (180, 130,  70),  # steel blue
    ( 80, 175,  76),  # leaf green
    (181,  63,  81),  # cobalt violet
    (  0, 215, 255),  # warm yellow
    (102,  51, 255),  # bright rose
)

# Detection confidence thresholds -> BGR colours (aligned with UI legend)
_CONF_HIGH_THRESHOLD: float = 0.50
_CONF_MED_THRESHOLD: float = 0.25
_CONF_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "high":   ( 60, 200,  60),  # >= 0.50: green
    "medium": (  0, 180, 255),  # 0.25..0.49: amber/orange
    "low":    ( 50,  70, 240),  # < 0.25: coral red
    "na":     (160, 160, 160),  # unavailable / coasted: slate grey
}

# Experimental crowd indicator state -> BGR overlay colours
_INDICATOR_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "CRITICAL":          (  0,   0, 220),  # red
    "HIGH":              (  0, 115, 255),  # deep orange
    "ELEVATED":          (  0, 190, 255),  # amber
    "NORMAL":            ( 60, 195,  80),  # green
    "INSUFFICIENT_DATA": (160, 160, 160),  # neutral slate
}
_INDICATOR_RANK: Dict[str, int] = {
    "INSUFFICIENT_DATA": 0,
    "NORMAL": 1,
    "ELEVATED": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}

# Colour used when explicit prediction lookup fails or confidence is unavailable
_DEFAULT_COLOUR: Tuple[int, int, int] = (180, 180, 180)   # neutral grey

# Drawing constants
_BOX_THICKNESS: int = 2
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE: float = 0.55
_FONT_THICKNESS: int = 1
_LABEL_PAD: int = 4   # pixels above bbox for text


def get_track_id_colour(track_id: int) -> Tuple[int, int, int]:
    """Return a deterministic, visually distinct BGR colour for a tracking ID."""
    idx = abs(int(track_id)) % len(_TRACK_ID_PALETTE)
    return _TRACK_ID_PALETTE[idx]


def get_confidence_colour(confidence: Optional[float]) -> Tuple[int, int, int]:
    """Map real detection confidence to a BGR colour without fabricating missing values."""
    if confidence is None or confidence <= 0.0:
        return _CONF_COLOURS["na"]
    if confidence >= _CONF_HIGH_THRESHOLD:
        return _CONF_COLOURS["high"]
    if confidence >= _CONF_MED_THRESHOLD:
        return _CONF_COLOURS["medium"]
    return _CONF_COLOURS["low"]


def _contrast_text_colour(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Choose black or white foreground text for crisp contrast over filled pills."""
    b, g, r = bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (15, 15, 15) if luminance >= 145.0 else (250, 250, 250)


class FrameAnnotator:
    """Annotates a single BGR video frame with tracking boxes, IDs, and semantic overlays.

    Supports three core visualization modes:
    - ``track_id``: deterministic per-``track_id`` palette (never greys out crowds
      or leaks scene-level predictions onto individual boxes).
    - ``confidence``: real detector confidence colour tiers (or grey when unavailable).
    - ``indicators``: scene/region overlay tinting driven by experimental M3.5 indicators
      while rendering pedestrian boxes in neutral tracking outlines.
    - ``auto`` (default for legacy backward compatibility): preserves explicit non-gated
      region/track ``RiskPrediction`` colouring for legacy callers and unit tests, while
      automatically rendering ``track_id`` colours whenever predictions are empty,
      gated (``CALIBRATION_REQUIRED``), or strictly scene-level.

    This class is stateless with respect to frames (optional per-frame context set via
    :meth:`set_frame_context` is consumed cleanly per call). Input frames are never mutated.
    """

    def __init__(
        self,
        visualization_mode: str = "auto",
        show_boxes: bool = True,
        show_track_ids: bool = True,
    ) -> None:
        mode = (visualization_mode or "auto").strip().lower()
        if mode not in VISUALIZATION_MODES:
            raise ValueError(
                f"Unsupported visualization_mode '{visualization_mode}'. "
                f"Expected one of {VISUALIZATION_MODES}."
            )
        self.visualization_mode: str = mode
        self.show_boxes: bool = bool(show_boxes)
        self.show_track_ids: bool = bool(show_track_ids)

        # Optional per-frame context (confidence, experimental indicators, regions)
        self._track_confidences: Dict[int, Optional[float]] = {}
        self._indicators: List[Any] = []
        self._region_measurements: Dict[str, Any] = {}
        self._region_polygons: Dict[str, np.ndarray] = {}

    def set_frame_context(
        self,
        *,
        track_confidences: Optional[Dict[int, Optional[float]]] = None,
        indicators: Optional[Sequence[Any]] = None,
        region_measurements: Optional[Dict[str, Any]] = None,
        region_polygons: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None,
    ) -> None:
        """Supply per-frame detector confidences and indicator state for rich modes."""
        self._track_confidences = dict(track_confidences or {})
        self._indicators = list(indicators or [])
        self._region_measurements = dict(region_measurements or {})
        self._region_polygons = {
            rid: np.asarray(pts, dtype=np.int32)
            for rid, pts in (region_polygons or {}).items()
            if len(pts) >= 3
        }

    @staticmethod
    def _is_pred_gated(pred: Optional[RiskPrediction]) -> bool:
        if pred is None:
            return False
        return (
            getattr(pred, "status", PredictionStatus.AVAILABLE)
            in (
                PredictionStatus.CALIBRATION_REQUIRED,
                PredictionStatus.INSUFFICIENT_DATA,
                PredictionStatus.UNAVAILABLE,
            )
            or str(getattr(pred, "label", "")).upper() == "CALIBRATION_REQUIRED"
        )

    def annotate(
        self,
        frame: np.ndarray,
        tracks: List[TrackItem],
        predictions: List[RiskPrediction],
    ) -> np.ndarray:
        """Annotate a single frame with bounding boxes, track IDs, and semantic overlays.

        Args:
            frame: BGR image as a NumPy ndarray ``(H, W, 3)``. Not mutated.
            tracks: Active tracks for this frame. May be empty.
            predictions: Model predictions for this frame. Scene-level predictions
                are never assigned as individual pedestrian classifications.

        Returns:
            A new annotated BGR ``np.ndarray``.

        Raises:
            CrowdFlowError: If an OpenCV drawing operation fails unexpectedly.
        """
        canvas: np.ndarray = frame.copy()

        try:
            active_mode = self._resolve_effective_mode(predictions)

            if active_mode == "indicators":
                self._draw_indicator_overlay(canvas)

            if not tracks or (not self.show_boxes and not self.show_track_ids):
                return canvas

            risk_map: Dict[int, RiskPrediction] = {
                p.region_id: p
                for p in predictions
                if getattr(p, "scope", None) != PredictionScope.SCENE
            }

            dense_mode = len(tracks) > 20
            for track in tracks:
                pred: Optional[RiskPrediction] = None
                if active_mode == "risk_legacy":
                    cand = risk_map.get(track.track_id)
                    if cand is not None and not self._is_pred_gated(cand):
                        pred = cand
                    colour = (
                        _RISK_COLOURS.get(pred.label, _DEFAULT_COLOUR)
                        if pred is not None
                        else _DEFAULT_COLOUR
                    )
                    label_suffix = None
                elif active_mode == "confidence":
                    conf_val = self._track_confidences.get(track.track_id)
                    colour = get_confidence_colour(conf_val)
                    label_suffix = f"{conf_val:.2f}" if (conf_val is not None and conf_val > 0.0) else "n/a"
                elif active_mode == "indicators":
                    # Individual pedestrians retain neutral identity styling (never scene risk labels)
                    colour = _DEFAULT_COLOUR
                    label_suffix = None
                else:
                    # "track_id" (default): deterministic vivid ID palette, zero risk fabrication
                    colour = get_track_id_colour(track.track_id)
                    label_suffix = None

                self._draw_track(
                    canvas,
                    track,
                    pred,
                    colour,
                    show_box=self.show_boxes,
                    show_id=self.show_track_ids,
                    dense_crowd=dense_mode,
                    label_suffix=label_suffix,
                    use_pill=(active_mode != "risk_legacy" or dense_mode),
                )
        except Exception as exc:
            raise CrowdFlowError(
                f"FrameAnnotator failed during OpenCV drawing: {exc}"
            ) from exc

        logger.debug("annotate(): drew %d track(s) on frame", len(tracks))
        return canvas

    def _resolve_effective_mode(self, predictions: List[RiskPrediction]) -> str:
        """Select effective rendering mode while never copying SCENE risk onto tracks."""
        if self.visualization_mode != "auto":
            return self.visualization_mode

        has_active_local_risk = any(
            getattr(p, "scope", None) != PredictionScope.SCENE and not self._is_pred_gated(p)
            for p in predictions
        )
        if has_active_local_risk:
            return "risk_legacy"
        return "track_id"

    def _draw_indicator_overlay(self, canvas: np.ndarray) -> None:
        """Render experimental region polygon tints or scene-level indicator border."""
        h, w = canvas.shape[:2]
        worst_state = "INSUFFICIENT_DATA"
        worst_name = "No Evaluated Indicators"

        for ind in self._indicators:
            raw_state = getattr(ind, "state", "INSUFFICIENT_DATA")
            state_str = raw_state.value if hasattr(raw_state, "value") else str(raw_state)
            if _INDICATOR_RANK.get(state_str, -1) > _INDICATOR_RANK.get(worst_state, -1):
                worst_state = state_str
                worst_name = str(getattr(ind, "name", getattr(ind, "indicator_id", "Indicator")))

        border_colour = _INDICATOR_COLOURS.get(worst_state, _INDICATOR_COLOURS["INSUFFICIENT_DATA"])

        # Draw any explicit region polygons if configured
        for rid, poly in self._region_polygons.items():
            if rid == "global_scene":
                continue
            reg_state = worst_state
            for ind in self._indicators:
                if str(getattr(ind, "region_id", "")) == rid:
                    rs = getattr(ind, "state", "INSUFFICIENT_DATA")
                    rs_str = rs.value if hasattr(rs, "value") else str(rs)
                    if _INDICATOR_RANK.get(rs_str, -1) > _INDICATOR_RANK.get(reg_state, -1):
                        reg_state = rs_str
            rc = _INDICATOR_COLOURS.get(reg_state, _DEFAULT_COLOUR)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], rc)
            cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0.0, dst=canvas)
            cv2.polylines(canvas, [poly], isClosed=True, color=rc, thickness=2)

        # Crisp scene-level frame border & compact header strip (experimental disclaimer)
        cv2.rectangle(canvas, (2, 2), (max(3, w - 3), max(3, h - 3)), border_colour, 3)
        banner_text = f"EXP. CROWD INDICATOR (SCENE): {worst_state} [{worst_name}]"
        cv2.rectangle(canvas, (8, max(8, h - 34)), (min(w - 8, 590), max(12, h - 8)), (20, 20, 20), -1)
        cv2.rectangle(canvas, (8, max(8, h - 34)), (min(w - 8, 590), max(12, h - 8)), border_colour, 1)
        cv2.rectangle(canvas, (14, max(12, h - 27)), (26, max(16, h - 15)), border_colour, -1)
        cv2.putText(
            canvas,
            banner_text,
            (34, max(22, h - 16)),
            _FONT,
            0.46,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_track(
        canvas: np.ndarray,
        track: TrackItem,
        pred: Optional[RiskPrediction],
        colour: Tuple[int, int, int],
        *,
        show_box: bool = True,
        show_id: bool = True,
        dense_crowd: bool = False,
        label_suffix: Optional[str] = None,
        use_pill: bool = False,
    ) -> None:
        """Draw a single track's bbox and compact readable ID/metric label."""
        h_img, w_img = canvas.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in track.bbox)

        if show_box:
            box_thick = 1 if dense_crowd else _BOX_THICKNESS
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, box_thick)

        if not show_id and pred is None and label_suffix is None:
            return
        if not show_id and pred is None:
            return

        parts: List[str] = []
        if show_id:
            parts.append(f"ID:{track.track_id}")
        if pred is not None:
            parts.append(f"{pred.label} {pred.confidence:.2f}")
        elif label_suffix is not None:
            parts.append(label_suffix)

        if not parts:
            return
        label = "  ".join(parts)

        font_scale = 0.36 if dense_crowd else _FONT_SCALE
        thickness = 1
        text_y = max(y1 - _LABEL_PAD, _LABEL_PAD + 10)

        if use_pill:
            (tw, th), baseline = cv2.getTextSize(label, _FONT, font_scale, thickness)
            pad_x = 2 if dense_crowd else 3
            pad_y = 2 if dense_crowd else 4
            px1 = max(0, min(w_img - tw - pad_x * 2, x1))
            py2 = max(th + pad_y, min(h_img - 1, y1 - 1))
            py1 = max(0, py2 - th - pad_y)
            px2 = min(w_img, px1 + tw + pad_x * 2)
            py2_box = min(h_img, py2 + max(1, baseline // 2))
            if dense_crowd:
                # Translucent dark pill avoids occluding neighbors in 100+ person crowds
                roi = canvas[py1:py2_box, px1:px2]
                if roi.size > 0:
                    dark = np.full_like(roi, (14, 16, 22))
                    cv2.addWeighted(dark, 0.72, roi, 0.28, 0.0, dst=roi)
                accent_w = min(3, max(1, px2 - px1))
                canvas[py1:py2_box, px1 : px1 + accent_w] = colour
                fg = (248, 248, 250)
            else:
                cv2.rectangle(canvas, (px1, py1), (px2, py2_box), colour, -1)
                fg = _contrast_text_colour(colour)
            cv2.putText(
                canvas,
                label,
                (px1 + pad_x + (2 if dense_crowd else 0), py2 - 1),
                _FONT,
                font_scale,
                fg,
                thickness,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                canvas,
                label,
                (x1, text_y),
                _FONT,
                font_scale,
                colour,
                thickness,
                cv2.LINE_AA,
            )
