"""Drawing helpers: boxes, crosshairs from the frame edges, HUD."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .analysis import Detection

SELECTED_COLOR = "#ff3b30"
_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Bright, well-separated colours on dark video frames.
_PALETTE = [
    "#3ddc97",
    "#4da3ff",
    "#ffd166",
    "#ff8fab",
    "#c77dff",
    "#22d3ee",
    "#f4a261",
    "#a3e635",
    "#f87171",
    "#93c5fd",
    "#facc15",
    "#2dd4bf",
    "#fb923c",
    "#e879f9",
]


def color_for(track_id: int) -> str:
    return _PALETTE[(track_id - 1) % len(_PALETTE)]


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def _clamp_box(
    box, width: int, height: int, min_size: int = 0
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if not min_size and (x2 - x1 < 2 or y2 - y1 < 2):
        return None
    if min_size:
        # A distant drone can be a couple of pixels wide; grow the rectangle
        # around its centre so the target stays visible at any frame size.
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half_w = max((x2 - x1) / 2.0, min_size / 2.0)
        half_h = max((y2 - y1) / 2.0, min_size / 2.0)
        x1, x2 = int(round(cx - half_w)), int(round(cx + half_w))
        y1, y2 = int(round(cy - half_h)), int(round(cy + half_h))
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))
    return x1, y1, x2, y2


def draw_detections(
    image: np.ndarray,
    detections: Iterable[Detection],
    selected: int | None = None,
    show_crosshair: bool = True,
) -> np.ndarray:
    """Draw boxes and edge-to-target crosshairs in place, return the image."""
    height, width = image.shape[:2]

    for det in detections:
        box = _clamp_box(det.box, width, height, min_size=18)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        is_selected = selected is not None and det.track_id == selected
        color_hex = SELECTED_COLOR if is_selected else color_for(det.track_id)
        color = hex_to_bgr(color_hex)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if show_crosshair:
            thickness = 2 if is_selected else 1
            # from each frame edge to the target
            cv2.line(image, (0, cy), (x1, cy), color, thickness, cv2.LINE_AA)
            cv2.line(image, (x2, cy), (width - 1, cy), color, thickness, cv2.LINE_AA)
            cv2.line(image, (cx, 0), (cx, y1), color, thickness, cv2.LINE_AA)
            cv2.line(image, (cx, y2), (cx, height - 1), color, thickness, cv2.LINE_AA)
            # small reticle around the centre
            cv2.circle(image, (cx, cy), 2, color, -1, cv2.LINE_AA)
            if is_selected:
                cv2.circle(image, (cx, cy), 9, color, 1, cv2.LINE_AA)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            3 if is_selected else 2,
            cv2.LINE_AA,
        )

        label = f"#{det.track_id} {det.score:.2f}"
        font_scale = 0.45
        (text_w, text_h), baseline = cv2.getTextSize(label, _FONT, font_scale, 1)
        label_y = y1 - 5
        if label_y - text_h - 3 < 0:
            label_y = y2 + text_h + 5
        label_x = min(x1, width - text_w - 9)
        label_x = max(0, label_x)
        cv2.rectangle(
            image,
            (label_x, label_y - text_h - 3),
            (label_x + text_w + 7, label_y + baseline),
            color,
            -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            (label_x + 4, label_y),
            _FONT,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return image


def draw_hud(image: np.ndarray, lines: list[str]) -> np.ndarray:
    """Bottom-left semi-transparent info block."""
    if not lines:
        return image
    height, width = image.shape[:2]
    font_scale, line_h, pad = 0.5, 20, 8
    text_w = max(
        cv2.getTextSize(line, _FONT, font_scale, 1)[0][0] for line in lines
    )
    box_h = len(lines) * line_h + pad
    x0, y0 = 8, height - 8 - box_h
    x1, y1 = min(width - 1, x0 + text_w + 2 * pad), height - 8
    if x0 >= x1 or y0 >= y1:
        return image

    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)

    for i, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (x0 + pad, y0 + pad + line_h * i + 14),
            _FONT,
            font_scale,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
    return image
