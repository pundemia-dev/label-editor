"""Automatic bird/object pre-labeling for images and videos.

The heavy lifting is done by a pretrained Ultralytics COCO detector (the
``bird`` class by default).  A small offline tracker links per-frame
detections into persistent tracks.  The output can be imported into CVAT
(boxes + tracks), used directly as YOLO labels, or reviewed as an annotated
video.

Run:

    uv run label-autolabel input.mp4 \
        --out input_autolabel

The tracker is intentionally simple (constant-velocity prediction + Hungarian
matching), which is enough for a flock of birds in a fixed/panning camera;
appearance re-identification is not used because all birds look alike.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.ops import linear_sum_assignment


IMAGE_EXTS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
TRACK_COLORS = [
    (60, 220, 60),
    (255, 80, 80),
    (80, 180, 255),
    (255, 180, 60),
    (230, 80, 230),
    (0, 230, 230),
    (120, 120, 255),
    (255, 255, 80),
]
CLASS_COLORS = [
    (60, 220, 60),
    (255, 80, 80),
    (80, 180, 255),
    (255, 180, 60),
    (230, 80, 230),
]


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class Detection:
    box: Box
    score: float
    cls: int  # local class id used by every output format


@dataclass
class Observation:
    frame: int
    box: Box
    score: float


@dataclass
class _Track:
    uid: int
    cls: int
    last_frame: int
    last_box: Box
    vx: float = 0.0
    vy: float = 0.0
    obs: dict[int, Observation] = field(default_factory=dict)


def _clean_name(value: str, fallback: str = "autolabel") -> str:
    value = re.sub(r'[\\/:*?"<>|]+', "_", value).strip(" .")
    return value or fallback


def _iou(a: Box, b: Box) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = max(1e-9, a.width * a.height + b.width * b.height - inter)
    return inter / union


def _clip_box(box: Box, width: int, height: int) -> Box:
    x1 = min(max(0.0, box.x1), float(width - 1))
    y1 = min(max(0.0, box.y1), float(height - 1))
    x2 = min(max(x1 + 1.0, box.x2), float(width))
    y2 = min(max(y1 + 1.0, box.y2), float(height))
    return Box(x1, y1, x2, y2)


def _lerp_box(a: Box, b: Box, t: float) -> Box:
    return Box(
        a.x1 + (b.x1 - a.x1) * t,
        a.y1 + (b.y1 - a.y1) * t,
        a.x2 + (b.x2 - a.x2) * t,
        a.y2 + (b.y2 - a.y2) * t,
    )


def _nms(detections: list[Detection], iou_thresh: float = 0.6) -> list[Detection]:
    """Class-wise NMS used after tiled inference."""
    by_class: dict[int, list[Detection]] = defaultdict(list)
    for det in detections:
        by_class[det.cls].append(det)
    kept: list[Detection] = []
    for cls_dets in by_class.values():
        cls_dets.sort(key=lambda d: d.score, reverse=True)
        selected: list[Detection] = []
        for det in cls_dets:
            if all(_iou(det.box, other.box) <= iou_thresh for other in selected):
                selected.append(det)
        kept.extend(selected)
    kept.sort(key=lambda d: d.score, reverse=True)
    return kept


def _tile_starts(total: int, tile: int, stride: int) -> list[int]:
    if total <= tile:
        return [0]
    starts = list(range(0, total - tile + 1, stride))
    if starts[-1] != total - tile:
        starts.append(total - tile)
    return starts


def _make_tiles(width: int, height: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if tile_size <= 0 or (width <= tile_size and height <= tile_size):
        return []
    overlap = min(max(overlap, 0.0), 0.9)
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = _tile_starts(width, tile_size, stride)
    ys = _tile_starts(height, tile_size, stride)
    return [
        (x1, y1, min(x1 + tile_size, width), min(y1 + tile_size, height))
        for y1 in ys
        for x1 in xs
    ]


class Detector:
    def __init__(
        self,
        model: YOLO,
        input_to_local: dict[int, int],
        input_classes: list[int],
        *,
        conf: float,
        image_conf: float,
        imgsz: int,
        device: str,
        iou: float,
        dedup_iou: float,
        max_det: int,
        tile_size: int,
        tile_overlap: float,
        tile_nms_iou: float,
    ) -> None:
        self.model = model
        self.input_to_local = input_to_local
        self.input_classes = input_classes
        self.conf = conf
        self.image_conf = image_conf
        self.imgsz = imgsz
        self.device = device
        self.iou = iou
        self.dedup_iou = dedup_iou
        self.max_det = max_det
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.tile_nms_iou = tile_nms_iou

    def _raw(self, frame: np.ndarray, conf: float) -> list[Detection]:
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=conf,
            iou=self.iou,
            max_det=self.max_det,
            classes=self.input_classes,
            device=self.device,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        detections: list[Detection] = []
        for (x1, y1, x2, y2), score, cls in zip(xyxy, scores, classes):
            local = self.input_to_local.get(int(cls))
            if local is None:
                continue
            detections.append(
                Detection(Box(float(x1), float(y1), float(x2), float(y2)), float(score), local)
            )
        return detections

    def detect(self, frame: np.ndarray, *, single_image: bool = False, conf: float | None = None) -> list[Detection]:
        if conf is None:
            conf = self.image_conf if single_image else self.conf
        height, width = frame.shape[:2]
        tiles = _make_tiles(width, height, self.tile_size, self.tile_overlap)
        if not tiles:
            return _nms(self._raw(frame, conf), self.dedup_iou)

        detections = self._raw(frame, conf)
        for x1, y1, x2, y2 in tiles:
            tile = frame[y1:y2, x1:x2]
            for det in self._raw(tile, conf):
                det.box = Box(
                    det.box.x1 + x1,
                    det.box.y1 + y1,
                    det.box.x2 + x1,
                    det.box.y2 + y1,
                )
                detections.append(det)
        return _nms(detections, self.tile_nms_iou)


class SimpleTracker:
    """Constant-velocity tracker with ByteTrack-like low-confidence matching."""

    def __init__(
        self,
        *,
        fps: float,
        stride: int,
        max_age_seconds: float,
        gate_scale: float,
        min_gate: float,
        new_track_conf: float,
    ) -> None:
        self.fps = fps
        self.stride = max(1, stride)
        self.max_age_frames = max(2 * self.stride, int(round(max_age_seconds * fps)))
        self.gate_scale = gate_scale
        self.min_gate = min_gate
        self.new_track_conf = new_track_conf
        self.tracks: list[_Track] = []
        self.finished: list[_Track] = []
        self._next_uid = 0

    def _predict(self, track: _Track, frame: int) -> tuple[Box, float, float]:
        dt = frame - track.last_frame
        cx, cy = track.last_box.center
        w, h = track.last_box.width, track.last_box.height
        pcx = cx + track.vx * dt
        pcy = cy + track.vy * dt
        return Box(pcx - w / 2.0, pcy - h / 2.0, pcx + w / 2.0, pcy + h / 2.0), pcx, pcy

    def update(self, frame: int, detections: Sequence[Detection]) -> None:
        alive: list[_Track] = []
        for track in self.tracks:
            if frame - track.last_frame > self.max_age_frames:
                self.finished.append(track)
            else:
                alive.append(track)
        self.tracks = alive

        classes = {d.cls for d in detections} | {t.cls for t in self.tracks}
        for cls in sorted(classes):
            cls_tracks = [t for t in self.tracks if t.cls == cls]
            cls_dets = [d for d in detections if d.cls == cls]
            matched_track_idx: set[int] = set()
            matched_det_idx: set[int] = set()

            if cls_tracks and cls_dets:
                predictions = [self._predict(t, frame) for t in cls_tracks]
                costs = np.ones((len(cls_tracks), len(cls_dets)), dtype=np.float64)
                for i, track in enumerate(cls_tracks):
                    pred_box, pcx, pcy = predictions[i]
                    gate = max(self.min_gate, self.gate_scale * max(track.last_box.width, track.last_box.height))
                    for j, det in enumerate(cls_dets):
                        dcx, dcy = det.box.center
                        dist = math.hypot(dcx - pcx, dcy - pcy)
                        if dist > gate:
                            continue
                        overlap = _iou(pred_box, det.box)
                        # Valid matches are < 1.0, forbidden pairs stay at 1.0.
                        costs[i, j] = 0.5 * (1.0 - overlap) + 0.45 * (dist / gate)

                rows, cols = linear_sum_assignment(costs)
                for i, j in zip(rows, cols):
                    if costs[i, j] >= 1.0:
                        continue
                    track = cls_tracks[i]
                    det = cls_dets[j]
                    dt = max(1, frame - track.last_frame)
                    old_cx, old_cy = track.last_box.center
                    new_cx, new_cy = det.box.center
                    inst_vx = (new_cx - old_cx) / dt
                    inst_vy = (new_cy - old_cy) / dt
                    track.vx = 0.5 * inst_vx + 0.5 * track.vx
                    track.vy = 0.5 * inst_vy + 0.5 * track.vy
                    track.last_frame = frame
                    track.last_box = det.box
                    track.obs[frame] = Observation(frame, det.box, det.score)
                    matched_track_idx.add(i)
                    matched_det_idx.add(j)

            for j, det in enumerate(cls_dets):
                if j in matched_det_idx:
                    continue
                if det.score < self.new_track_conf:
                    continue
                track = _Track(
                    uid=self._next_uid,
                    cls=cls,
                    last_frame=frame,
                    last_box=det.box,
                )
                self._next_uid += 1
                track.obs[frame] = Observation(frame, det.box, det.score)
                self.tracks.append(track)

    def reset(self) -> None:
        self.finished.extend(self.tracks)
        self.tracks = []

    def all_tracks(self) -> list[_Track]:
        return [*self.finished, *self.tracks]


@dataclass
class TrackSegment:
    track_id: int
    cls: int
    observations: list[Observation]

    @property
    def start_frame(self) -> int:
        return self.observations[0].frame

    @property
    def end_frame(self) -> int:
        return self.observations[-1].frame

    @property
    def mean_conf(self) -> float:
        return sum(o.score for o in self.observations) / max(1, len(self.observations))


def _build_segments(
    tracks: Iterable[_Track],
    *,
    fps: float,
    stride: int,
    max_gap_seconds: float,
    min_hits: int,
    min_duration_seconds: float,
    min_track_conf: float,
    frame_count: int,
) -> list[TrackSegment]:
    max_gap_frames = max(2 * stride, int(round(max_gap_seconds * fps)))
    accepted: list[TrackSegment] = []
    for track in tracks:
        obs = sorted(track.obs.values(), key=lambda o: o.frame)
        if not obs:
            continue
        parts: list[list[Observation]] = []
        start = 0
        for i in range(1, len(obs)):
            if obs[i].frame - obs[i - 1].frame > max_gap_frames:
                parts.append(obs[start:i])
                start = i
        parts.append(obs[start:])
        for part in parts:
            part = [o for o in part if 0 <= o.frame < frame_count]
            if not part:
                continue
            hits = len(part)
            span = part[-1].frame - part[0].frame + 1
            duration = span / fps
            mean_conf = sum(o.score for o in part) / hits
            if hits < min_hits or duration < min_duration_seconds or mean_conf < min_track_conf:
                continue
            accepted.append(TrackSegment(track_id=-1, cls=track.cls, observations=part))

    accepted.sort(
        key=lambda s: (s.start_frame, round(s.observations[0].box.center[0], 3), s.observations[0].box.center[1])
    )
    for new_id, segment in enumerate(accepted):
        segment.track_id = new_id
    return accepted


def _expand_segment(
    segment: TrackSegment,
    width: int,
    height: int,
) -> dict[int, tuple[Box, float, bool]]:
    """Return ``frame -> (box, confidence, interpolated)`` for every frame in a segment."""
    by_frame = {o.frame: o for o in segment.observations}
    frames = sorted(by_frame)
    result: dict[int, tuple[Box, float, bool]] = {}
    for i, frame in enumerate(frames):
        result[frame] = (_clip_box(by_frame[frame].box, width, height), by_frame[frame].score, False)
        if i + 1 >= len(frames):
            continue
        next_obs = by_frame[frames[i + 1]]
        prev_obs = by_frame[frame]
        gap = next_obs.frame - frame
        for missing in range(frame + 1, next_obs.frame):
            t = (missing - frame) / gap
            box = _lerp_box(prev_obs.box, next_obs.box, t)
            conf = min(prev_obs.score, next_obs.score)
            result[missing] = (_clip_box(box, width, height), conf, True)
    return result


def _format_number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{value:.0f}"


def _write_cvat_video(
    path: Path,
    *,
    video_name: str,
    width: int,
    height: int,
    fps: float,
    frame_count: int,
    class_names: list[str],
    frame_boxes: dict[int, list[dict[str, Any]]],
    track_meta: list[dict[str, Any]],
) -> None:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = Path(video_name).stem
    ET.SubElement(task, "size").text = str(frame_count)
    ET.SubElement(task, "mode").text = "interpolation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker")
    ET.SubElement(task, "created").text = time.strftime("%Y-%m-%d %H:%M:%S")
    ET.SubElement(task, "updated").text = time.strftime("%Y-%m-%d %H:%M:%S")
    labels = ET.SubElement(task, "labels")
    for cls, name in enumerate(class_names):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = name
        color = CLASS_COLORS[cls % len(CLASS_COLORS)]
        ET.SubElement(label, "color").text = "#{:02x}{:02x}{:02x}".format(color[2], color[1], color[0])
        ET.SubElement(label, "type").text = "rectangle"
        ET.SubElement(label, "attributes")
    original_size = ET.SubElement(task, "original_size")
    ET.SubElement(original_size, "width").text = str(width)
    ET.SubElement(original_size, "height").text = str(height)
    ET.SubElement(task, "source").text = video_name
    ET.SubElement(task, "start_frame").text = "0"
    ET.SubElement(task, "stop_frame").text = str(max(0, frame_count - 1))

    for meta_row in track_meta:
        track_id = int(meta_row["id"])
        cls = int(meta_row["cls"])
        label_name = class_names[cls]
        track_el = ET.SubElement(
            root,
            "track",
            id=str(track_id),
            label=label_name,
            source="auto",
        )
        track_frames = [
            frame
            for frame, boxes in frame_boxes.items()
            if any(int(b["track_id"]) == track_id for b in boxes)
        ]
        for frame in sorted(track_frames):
            box = next(b for b in frame_boxes[frame] if int(b["track_id"]) == track_id)
            box_el = ET.SubElement(
                track_el,
                "box",
                frame=str(frame),
                keyframe="1",
                outside="0",
                occluded="0",
                xtl=_format_number(box["x1"]),
                ytl=_format_number(box["y1"]),
                xbr=_format_number(box["x2"]),
                ybr=_format_number(box["y2"]),
                z_order="0",
            )
            box_el.text = None
        end_frame = track_frames[-1] if track_frames else 0
        if end_frame + 1 < frame_count:
            last = next(b for b in frame_boxes[end_frame] if int(b["track_id"]) == track_id)
            ET.SubElement(
                track_el,
                "box",
                frame=str(end_frame + 1),
                keyframe="1",
                outside="1",
                occluded="0",
                xtl=_format_number(last["x1"]),
                ytl=_format_number(last["y1"]),
                xbr=_format_number(last["x2"]),
                ybr=_format_number(last["y2"]),
                z_order="0",
            )

    ET.indent(root, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_cvat_images(
    path: Path,
    *,
    task_name: str,
    class_names: list[str],
    images: list[dict[str, Any]],
) -> None:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(images))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker")
    ET.SubElement(task, "created").text = time.strftime("%Y-%m-%d %H:%M:%S")
    ET.SubElement(task, "updated").text = time.strftime("%Y-%m-%d %H:%M:%S")
    labels = ET.SubElement(task, "labels")
    for cls, name in enumerate(class_names):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = name
        ET.SubElement(label, "type").text = "rectangle"
        ET.SubElement(label, "attributes")

    for image_id, image in enumerate(images):
        image_el = ET.SubElement(
            root,
            "image",
            id=str(image_id),
            name=str(image["cvat_name"]),
            width=str(image["width"]),
            height=str(image["height"]),
        )
        for det in image["detections"]:
            box_el = ET.SubElement(
                image_el,
                "box",
                label=class_names[int(det["cls"])],
                xtl=_format_number(det["x1"]),
                ytl=_format_number(det["y1"]),
                xbr=_format_number(det["x2"]),
                ybr=_format_number(det["y2"]),
                occluded="0",
                z_order="0",
            )
            box_el.text = None

    ET.indent(root, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_yolo_label(path: Path, boxes: Sequence[dict[str, Any]], width: int, height: int) -> None:
    lines: list[str] = []
    for box in boxes:
        x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
        x1 = min(max(0.0, x1), float(width))
        x2 = min(max(0.0, x2), float(width))
        y1 = min(max(0.0, y1), float(height))
        y2 = min(max(0.0, y2), float(height))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        lines.append(f"{int(box['cls'])} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _draw_annotation(
    frame: np.ndarray,
    boxes: Sequence[dict[str, Any]],
    class_names: list[str],
    *,
    scale: float,
    out_size: tuple[int, int] | None = None,
    show_tracks: bool,
    frame_idx: int | None = None,
) -> np.ndarray:
    out = frame.copy()
    if out_size is not None:
        scale_x = out_size[0] / frame.shape[1]
        scale_y = out_size[1] / frame.shape[0]
        out = cv2.resize(out, out_size, interpolation=cv2.INTER_AREA)
    else:
        scale_x = scale_y = scale
        if scale != 1.0:
            out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    for box in boxes:
        color = (
            TRACK_COLORS[int(box["track_id"]) % len(TRACK_COLORS)]
            if show_tracks and box.get("track_id") is not None
            else CLASS_COLORS[int(box["cls"]) % len(CLASS_COLORS)]
        )
        x1 = int(round(float(box["x1"]) * scale_x))
        y1 = int(round(float(box["y1"]) * scale_y))
        x2 = int(round(float(box["x2"]) * scale_x))
        y2 = int(round(float(box["y2"]) * scale_y))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        name = class_names[int(box["cls"])]
        if show_tracks and box.get("track_id") is not None:
            text = f"#{int(box['track_id'])}"
        elif box.get("score") is not None:
            text = f"{name} {float(box['score']):.2f}"
        else:
            text = name
        ty = max(10, y1 - 3)
        cv2.putText(out, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    if frame_idx is not None:
        cv2.putText(
            out,
            f"frame {frame_idx}",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"frame {frame_idx}",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def _prepare_output_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise SystemExit(
            f"output directory is not empty: {path}\n"
            "pass --overwrite to reuse it, or choose another --out"
        )
    path.mkdir(parents=True, exist_ok=True)


def _resolve_classes(model: YOLO, spec: str) -> tuple[list[int], dict[int, int], list[str]]:
    names_raw = model.names
    if isinstance(names_raw, dict):
        names = {int(k): str(v) for k, v in names_raw.items()}
    else:
        names = {i: str(v) for i, v in enumerate(names_raw)}
    lower_to_id = {name.lower(): idx for idx, name in names.items()}
    requested = spec.strip()
    if not requested:
        requested = "bird"
    if requested.lower() == "all":
        input_ids = sorted(names)
        output_names = [names[i] for i in input_ids]
    else:
        tokens = [token.strip() for token in requested.split(",") if token.strip()]
        input_ids = []
        output_names = []
        for token in tokens:
            key = token.lower()
            if key not in lower_to_id:
                choices = ", ".join(f"{i}:{n}" for i, n in sorted(names.items())[:30])
                raise SystemExit(
                    f"class {token!r} is not present in the model; available: {choices}"
                )
            input_ids.append(lower_to_id[key])
            output_names.append(names[lower_to_id[key]])
    input_to_local = {class_id: local for local, class_id in enumerate(input_ids)}
    return input_ids, input_to_local, output_names


def _scan_inputs(inputs: Sequence[str], recursive: bool) -> tuple[list[Path], list[Path], list[Path]]:
    videos: list[Path] = []
    images: list[Path] = []
    image_dirs: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise SystemExit(f"input does not exist: {path}")
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix in VIDEO_EXTS:
                videos.append(path)
            elif suffix in IMAGE_EXTS:
                images.append(path)
            else:
                raise SystemExit(f"unsupported input type: {path}")
            continue
        if not path.is_dir():
            raise SystemExit(f"not a file or directory: {path}")
        image_dirs.append(path)
        iterator = path.rglob("*") if recursive else path.iterdir()
        found_any = False
        for child in sorted(iterator):
            if not child.is_file():
                continue
            suffix = child.suffix.lower()
            if suffix in VIDEO_EXTS:
                videos.append(child)
                found_any = True
            elif suffix in IMAGE_EXTS:
                images.append(child)
                found_any = True
        if not found_any:
            print(f"warning: no images or videos found in {path}", file=sys.stderr)
    return images, videos, image_dirs


def _estimate_background_motion(video_path: Path, width: int, height: int) -> np.ndarray:
    """Estimate per-frame background translation with sparse optical flow.

    The result has shape ``(num_frames - 1, 2)`` and is expressed in source
    pixels: ``flow[i]`` is the motion of the background from frame ``i`` to
    ``i + 1``.  A median of all tracked background features is used, so small
    moving objects (birds) and the watermark do not affect it.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot reopen video for background motion: {video_path}")
    proc_w = min(width, 540)
    proc_h = max(1, int(round(height * proc_w / max(1, width))))
    sx = width / proc_w
    sy = height / proc_h
    prev: np.ndarray | None = None
    flows: list[tuple[float, float]] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(
                cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            if prev is not None:
                pts = cv2.goodFeaturesToTrack(
                    prev,
                    maxCorners=400,
                    qualityLevel=0.01,
                    minDistance=8,
                    blockSize=7,
                )
                movement = (float("nan"), float("nan"))
                if pts is not None and len(pts) >= 4:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                        prev, gray, pts, None, winSize=(21, 21), maxLevel=3
                    )
                    back, st2, _ = cv2.calcOpticalFlowPyrLK(
                        gray, prev, nxt, None, winSize=(21, 21), maxLevel=3
                    )
                    good = (
                        (st.ravel() == 1)
                        & (st2.ravel() == 1)
                        & (np.linalg.norm(pts - back, axis=2).ravel() < 1.0)
                    )
                    if int(good.sum()) >= 4:
                        delta = (nxt[good] - pts[good]).reshape(-1, 2)
                        dx, dy = np.median(delta, axis=0)
                        movement = (float(dx) * sx, float(dy) * sy)
                flows.append(movement)
            prev = gray
    finally:
        cap.release()
    return np.asarray(flows, dtype=np.float64)


def _filter_background_segments(
    segments: Sequence[TrackSegment],
    flows: np.ndarray,
    *,
    width: int,
    height: int,
    max_speed: float,
    min_diagonal: float,
    max_conf: float,
    huge_diagonal: float,
) -> tuple[list[TrackSegment], list[tuple[int, float, float, float]]]:
    """Drop static, large, low-confidence boxes that are usually background parts."""
    kept: list[TrackSegment] = []
    removed: list[tuple[int, float, float, float]] = []
    for segment in segments:
        expanded = _expand_segment(segment, width, height)
        frames = sorted(expanded)
        residuals: list[float] = []
        for frame in frames:
            if frame + 1 not in expanded or frame >= len(flows):
                continue
            flow = flows[frame]
            if not np.isfinite(flow).all():
                continue
            c1 = np.asarray(expanded[frame][0].center)
            c2 = np.asarray(expanded[frame + 1][0].center)
            residuals.append(float(np.linalg.norm(c2 - c1 - flow)))
        diagonal = statistics.median(
            math.hypot(box.width, box.height) for box, _conf, _interp in expanded.values()
        )
        mean_conf = segment.mean_conf
        median_residual = statistics.median(residuals) if residuals else float("inf")
        static_background_like = (
            median_residual <= max_speed
            and diagonal >= min_diagonal
            and mean_conf <= max_conf
        )
        huge_low_conf = diagonal >= huge_diagonal and mean_conf <= max_conf
        if static_background_like or huge_low_conf:
            removed.append((segment.track_id, median_residual, diagonal, mean_conf))
        else:
            kept.append(segment)
    return kept, removed


def _process_video(
    video_path: Path,
    out_dir: Path,
    *,
    detector: Detector,
    class_names: list[str],
    args: argparse.Namespace,
    model_name: str,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"invalid video dimensions: {width}x{height}")

    stride = max(1, int(args.stride))
    tracker = SimpleTracker(
        fps=fps,
        stride=stride,
        max_age_seconds=args.max_age_seconds,
        gate_scale=args.gate_scale,
        min_gate=args.min_gate,
        new_track_conf=args.new_track_conf,
    )
    batch_frames: list[np.ndarray] = []
    batch_indices: list[int] = []
    last_gray: np.ndarray | None = None
    cut_since_keyframe = False
    frame_idx = 0
    last_keyframe: int | None = None
    last_seen_frame: np.ndarray | None = None
    last_seen_idx = -1
    processed_keyframes = 0
    start_time = time.time()
    last_report = start_time

    def flush_batch() -> None:
        nonlocal processed_keyframes
        if not batch_frames:
            return
        if detector.tile_size > 0:
            for batch_idx, frame in zip(batch_indices, batch_frames):
                tracker.update(batch_idx, detector.detect(frame, conf=detector.conf))
                processed_keyframes += 1
            batch_frames.clear()
            batch_indices.clear()
            return
        predictions = detector.model.predict(
            batch_frames,
            imgsz=detector.imgsz,
            conf=detector.conf,
            iou=detector.iou,
            max_det=detector.max_det,
            classes=detector.input_classes,
            device=detector.device,
            verbose=False,
        )
        for batch_idx, result in zip(batch_indices, predictions):
            if result.boxes is None or len(result.boxes) == 0:
                detections: list[Detection] = []
            else:
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                scores = result.boxes.conf.detach().cpu().numpy()
                classes = result.boxes.cls.detach().cpu().numpy().astype(int)
                detections = []
                for (x1, y1, x2, y2), score, cls in zip(xyxy, scores, classes):
                    local = detector.input_to_local.get(int(cls))
                    if local is None:
                        continue
                    detections.append(
                        Detection(Box(float(x1), float(y1), float(x2), float(y2)), float(score), local)
                    )
            detections = _nms(detections, detector.dedup_iou)
            tracker.update(batch_idx, detections)
            processed_keyframes += 1
        batch_frames.clear()
        batch_indices.clear()

    print(
        f"[video] {video_path.name}: {width}x{height}, {fps:.2f} fps, "
        f"{reported_count or '?'} frames; stride={stride}, imgsz={args.imgsz}, conf={args.conf}",
        flush=True,
    )
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        last_seen_frame = frame
        last_seen_idx = frame_idx
        if frame_idx % stride == 0:
            if cut_since_keyframe and last_keyframe is not None:
                flush_batch()
                tracker.reset()
                cut_since_keyframe = False
            batch_frames.append(frame)
            batch_indices.append(frame_idx)
            last_keyframe = frame_idx
            if len(batch_frames) >= args.batch_size:
                flush_batch()

        if args.cut_threshold > 0 and (frame_idx % max(1, args.cut_check_stride) == 0):
            gray = cv2.cvtColor(
                cv2.resize(frame, (96, 160), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)
            if last_gray is not None:
                if float(np.mean(np.abs(gray - last_gray))) > args.cut_threshold:
                    cut_since_keyframe = True
            last_gray = gray

        frame_idx += 1
        if frame_idx % max(1, int(fps)) == 0:
            now = time.time()
            if now - last_report >= 5.0:
                print(
                    f"  {frame_idx} frames, {processed_keyframes} keyframes, "
                    f"{frame_idx / max(1e-6, now - start_time):.1f} fps",
                    flush=True,
                )
                last_report = now

    # Make sure the final frame is not silently dropped when frame_count is
    # not a multiple of the detection stride.
    if last_seen_frame is not None and last_seen_idx % stride != 0:
        if cut_since_keyframe and last_keyframe is not None:
            flush_batch()
            tracker.reset()
        batch_frames.append(last_seen_frame)
        batch_indices.append(last_seen_idx)
    flush_batch()
    cap.release()
    frame_count = frame_idx
    if reported_count:
        # The decoder is authoritative; CAP_PROP_FRAME_COUNT is often rounded.
        frame_count = frame_idx
    elapsed = time.time() - start_time
    print(f"  done: {frame_count} frames in {elapsed:.1f}s", flush=True)

    segments = _build_segments(
        tracker.all_tracks(),
        fps=fps,
        stride=stride,
        max_gap_seconds=args.max_gap_seconds,
        min_hits=args.min_hits,
        min_duration_seconds=args.min_duration_seconds,
        min_track_conf=args.min_track_conf,
        frame_count=frame_count,
    )
    background_removed = 0
    if args.background_filter and segments:
        background_flows = _estimate_background_motion(video_path, width, height)
        segments, removed = _filter_background_segments(
            segments,
            background_flows,
            width=width,
            height=height,
            max_speed=args.background_max_speed,
            min_diagonal=args.background_min_diagonal,
            max_conf=args.background_max_conf,
            huge_diagonal=args.background_huge_diagonal,
        )
        background_removed = len(removed)
        for new_id, segment in enumerate(segments):
            segment.track_id = new_id
        print(
            f"  background filter: removed {background_removed} track(s), "
            f"kept {len(segments)}",
            flush=True,
        )

    frame_boxes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    track_meta: list[dict[str, Any]] = []
    for segment in segments:
        expanded = _expand_segment(segment, width, height)
        for frame, (box, conf, interpolated) in expanded.items():
            frame_boxes[frame].append(
                {
                    "track_id": segment.track_id,
                    "cls": segment.cls,
                    "x1": box.x1,
                    "y1": box.y1,
                    "x2": box.x2,
                    "y2": box.y2,
                    "score": conf,
                    "interpolated": interpolated,
                }
            )
        track_meta.append(
            {
                "id": segment.track_id,
                "cls": segment.cls,
                "start_frame": segment.start_frame,
                "end_frame": segment.end_frame,
                "frames": len(expanded),
                "hits": len(segment.observations),
                "mean_conf": segment.mean_conf,
            }
        )
    frame_boxes = {frame: sorted(boxes, key=lambda b: (b["track_id"], b["x1"], b["y1"])) for frame, boxes in frame_boxes.items()}

    # CVAT XML for video has one track per object; every frame is a keyframe.
    if not args.no_cvat:
        _write_cvat_video(
            out_dir / "annotations" / f"{video_path.stem}.xml",
            video_name=video_path.name,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            class_names=class_names,
            frame_boxes=frame_boxes,
            track_meta=track_meta,
        )

    if not args.no_yolo:
        for frame in range(frame_count):
            _write_yolo_label(
                out_dir / "labels" / f"{frame:06d}.txt",
                frame_boxes.get(frame, []),
                width,
                height,
            )
        (out_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    if not args.no_csv:
        with (out_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["frame", "track_id", "label", "x1", "y1", "x2", "y2", "conf", "interpolated"])
            for frame in range(frame_count):
                for box in frame_boxes.get(frame, []):
                    writer.writerow(
                        [
                            frame,
                            box["track_id"],
                            class_names[int(box["cls"])],
                            f"{box['x1']:.2f}",
                            f"{box['y1']:.2f}",
                            f"{box['x2']:.2f}",
                            f"{box['y2']:.2f}",
                            f"{box['score']:.4f}",
                            int(bool(box["interpolated"])),
                        ]
                    )

    if not args.no_json:
        payload = {
            "task": "video",
            "source": str(video_path),
            "name": video_path.name,
            "width": width,
            "height": height,
            "fps": fps,
            "frames": frame_count,
            "model": model_name,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "stride": stride,
            "classes": class_names,
            "tracks": track_meta,
            "frame_boxes": [
                {
                    "frame": frame,
                    "boxes": [
                        {
                            "track_id": box["track_id"],
                            "label": class_names[int(box["cls"])],
                            "x1": round(float(box["x1"]), 2),
                            "y1": round(float(box["y1"]), 2),
                            "x2": round(float(box["x2"]), 2),
                            "y2": round(float(box["y2"]), 2),
                            "conf": round(float(box["score"]), 4),
                            "interpolated": bool(box["interpolated"]),
                        }
                        for box in frame_boxes.get(frame, [])
                    ],
                }
                for frame in range(frame_count)
            ],
            "summary": {
                "tracks": len(segments),
                "boxes": sum(len(boxes) for boxes in frame_boxes.values()),
                "frames_with_boxes": len(frame_boxes),
                "detections": sum(len(seg.observations) for seg in segments),
                "background_filter_removed_tracks": background_removed,
            },
        }
        (out_dir / "tracks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.preview:
        _write_video_preview(
            video_path,
            out_dir / "preview.mp4",
            frame_boxes=frame_boxes,
            class_names=class_names,
            max_height=args.preview_max_height,
            fps=fps,
            expected_width=width,
            expected_height=height,
        )

    return {
        "type": "video",
        "source": str(video_path),
        "out": str(out_dir),
        "frames": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "tracks": len(segments),
        "boxes": sum(len(boxes) for boxes in frame_boxes.values()),
        "frames_with_boxes": len(frame_boxes),
        "background_filter_removed_tracks": background_removed,
        "seconds": round(elapsed, 1),
    }


def _write_video_preview(
    video_path: Path,
    out_path: Path,
    *,
    frame_boxes: dict[int, list[dict[str, Any]]],
    class_names: list[str],
    max_height: int,
    fps: float,
    expected_width: int,
    expected_height: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot reopen video for preview: {video_path}")
    scale = 1.0
    if max_height > 0 and expected_height > max_height:
        scale = max_height / expected_height
    out_w = max(2, int(round(expected_width * scale)))
    out_h = max(2, int(round(expected_height * scale)))
    out_w -= out_w % 2
    out_h -= out_h % 2
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video writer: {out_path}")
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated = _draw_annotation(
                frame,
                frame_boxes.get(frame_idx, []),
                class_names,
                scale=scale,
                out_size=(out_w, out_h),
                show_tracks=True,
                frame_idx=frame_idx,
            )
            writer.write(annotated)
            frame_idx += 1
    finally:
        writer.release()
        cap.release()
    print(f"  preview: {out_path} ({frame_idx} frames)", flush=True)


def _process_images(
    image_paths: Sequence[Path],
    out_dir: Path,
    *,
    detector: Detector,
    class_names: list[str],
    args: argparse.Namespace,
    model_name: str,
    task_name: str,
) -> dict[str, Any]:
    if not image_paths:
        raise SystemExit("no images to process")
    used_stems: set[str] = set()
    records: list[dict[str, Any]] = []
    total_boxes = 0
    start_time = time.time()
    print(f"[images] {len(image_paths)} image(s), imgsz={args.imgsz}, conf={args.image_conf}", flush=True)
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"warning: cannot read {image_path}", file=sys.stderr)
            continue
        height, width = frame.shape[:2]
        detections = detector.detect(frame, single_image=True)
        # Make an output stem that is safe for labels and unique across a set.
        base = image_path.stem
        stem = base
        suffix = 1
        while stem in used_stems:
            stem = f"{base}_{suffix}"
            suffix += 1
        used_stems.add(stem)
        cvat_name = f"{stem}{image_path.suffix}"
        boxes = [
            {
                "cls": det.cls,
                "x1": det.box.x1,
                "y1": det.box.y1,
                "x2": det.box.x2,
                "y2": det.box.y2,
                "score": det.score,
            }
            for det in detections
        ]
        total_boxes += len(boxes)
        records.append(
            {
                "path": str(image_path),
                "out_stem": stem,
                "cvat_name": cvat_name,
                "width": width,
                "height": height,
                "boxes": boxes,
            }
        )
        if not args.no_yolo:
            _write_yolo_label(out_dir / "labels" / f"{stem}.txt", boxes, width, height)
        if args.preview:
            preview = _draw_annotation(
                frame,
                boxes,
                class_names,
                scale=min(1.0, args.preview_max_height / height) if args.preview_max_height > 0 else 1.0,
                show_tracks=False,
            )
            preview_path = out_dir / "previews" / f"{stem}.jpg"
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_path), preview, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    if not args.no_yolo:
        (out_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    if not args.no_cvat:
        _write_cvat_images(
            out_dir / "annotations" / f"{_clean_name(task_name)}.xml",
            task_name=task_name,
            class_names=class_names,
            images=[
                {
                    "cvat_name": rec["cvat_name"],
                    "width": rec["width"],
                    "height": rec["height"],
                    "detections": rec["boxes"],
                }
                for rec in records
            ],
        )
    if not args.no_csv:
        with (out_dir / "detections.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image", "label", "x1", "y1", "x2", "y2", "conf"])
            for rec in records:
                for box in rec["boxes"]:
                    writer.writerow(
                        [
                            rec["cvat_name"],
                            class_names[int(box["cls"])],
                            f"{box['x1']:.2f}",
                            f"{box['y1']:.2f}",
                            f"{box['x2']:.2f}",
                            f"{box['y2']:.2f}",
                            f"{box['score']:.4f}",
                        ]
                    )
    if not args.no_json:
        payload = {
            "task": "images",
            "name": task_name,
            "model": model_name,
            "imgsz": args.imgsz,
            "conf": args.image_conf,
            "classes": class_names,
            "images": [
                {
                    "source": rec["path"],
                    "name": rec["cvat_name"],
                    "width": rec["width"],
                    "height": rec["height"],
                    "detections": [
                        {
                            "label": class_names[int(box["cls"])],
                            "x1": round(float(box["x1"]), 2),
                            "y1": round(float(box["y1"]), 2),
                            "x2": round(float(box["x2"]), 2),
                            "y2": round(float(box["y2"]), 2),
                            "conf": round(float(box["score"]), 4),
                        }
                        for box in rec["boxes"]
                    ],
                }
                for rec in records
            ],
            "summary": {
                "images": len(records),
                "boxes": total_boxes,
                "images_with_boxes": sum(1 for rec in records if rec["boxes"]),
            },
        }
        (out_dir / "detections.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = time.time() - start_time
    return {
        "type": "images",
        "images": len(records),
        "out": str(out_dir),
        "boxes": total_boxes,
        "images_with_boxes": sum(1 for rec in records if rec["boxes"]),
        "seconds": round(elapsed, 1),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Automatic image/video pre-labeling with pretrained YOLO + a lightweight tracker. "
            "Writes CVAT XML, YOLO labels, JSON and an annotated preview."
        )
    )
    parser.add_argument("inputs", nargs="+", help="image/video files or directories")
    parser.add_argument("-o", "--out", type=Path, default=None, help="output directory")
    parser.add_argument("--model", default="yolo26m.pt", help="Ultralytics detector checkpoint")
    parser.add_argument(
        "--classes",
        default="bird",
        help="comma-separated model class names (e.g. 'bird' or 'bird,myclass'), or 'all'",
    )
    parser.add_argument("--conf", type=float, default=0.05, help="detection confidence for video")
    parser.add_argument(
        "--image-conf",
        type=float,
        default=0.20,
        help="detection confidence for still images (no temporal filtering)",
    )
    parser.add_argument("--imgsz", type=int, default=1280, help="inference image size")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or 0")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU passed to Ultralytics")
    parser.add_argument(
        "--dedup-iou",
        type=float,
        default=0.5,
        help="extra class-wise NMS applied to every frame's detections",
    )
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--stride", type=int, default=1, help="run detection every N frames")
    parser.add_argument("--batch-size", type=int, default=4, help="video detection batch size")
    parser.add_argument("--max-age-seconds", type=float, default=0.5, help="how long to keep a missed track")
    parser.add_argument("--max-gap-seconds", type=float, default=0.25, help="max gap filled by interpolation")
    parser.add_argument("--min-hits", type=int, default=3, help="minimum detection hits per track")
    parser.add_argument("--min-duration-seconds", type=float, default=0.1)
    parser.add_argument("--min-track-conf", type=float, default=0.12)
    parser.add_argument("--new-track-conf", type=float, default=0.10)
    parser.add_argument("--gate-scale", type=float, default=3.0, help="association radius in box sizes")
    parser.add_argument("--min-gate", type=float, default=40.0, help="minimum association radius, px")
    parser.add_argument("--tile-size", type=int, default=0, help="enable tiled inference (e.g. 768)")
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument("--tile-nms-iou", type=float, default=0.5)
    parser.add_argument(
        "--background-filter",
        action="store_true",
        help=(
            "drop static, large, low-confidence tracks and huge low-confidence boxes "
            "(roof edges, wires and similar background false positives); "
            "static perched birds with decent confidence are kept"
        ),
    )
    parser.add_argument("--background-max-speed", type=float, default=3.0)
    parser.add_argument("--background-min-diagonal", type=float, default=40.0)
    parser.add_argument("--background-max-conf", type=float, default=0.30)
    parser.add_argument("--background-huge-diagonal", type=float, default=100.0)
    parser.add_argument("--cut-threshold", type=float, default=35.0, help="scene-cut reset threshold; 0 disables")
    parser.add_argument("--cut-check-stride", type=int, default=1)
    parser.add_argument("--preview-max-height", type=int, default=960)
    parser.add_argument("--recursive", action="store_true", help="scan directories recursively")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty --out")
    parser.add_argument("--no-cvat", action="store_true")
    parser.add_argument("--no-yolo", action="store_true")
    parser.add_argument("--no-json", action="store_true")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.preview_max_height is not None and args.preview_max_height <= 0:
        args.preview_max_height = 0
    args.preview = not args.no_preview

    images, videos, image_dirs = _scan_inputs(args.inputs, args.recursive)
    if not images and not videos:
        raise SystemExit("nothing to process")

    model = YOLO(args.model)
    input_ids, input_to_local, class_names = _resolve_classes(model, args.classes)
    detector = Detector(
        model,
        input_to_local,
        input_ids,
        conf=args.conf,
        image_conf=args.image_conf,
        imgsz=args.imgsz,
        device=args.device,
        iou=args.iou,
        dedup_iou=args.dedup_iou,
        max_det=args.max_det,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        tile_nms_iou=args.tile_nms_iou,
    )

    # Build the job list.  Videos are always separate jobs; all image inputs
    # in one invocation are treated as one image-set job.
    jobs: list[dict[str, Any]] = []
    for video in videos:
        jobs.append({"type": "video", "path": video, "name": video.stem})
    if images:
        if len(image_dirs) == 1 and len(images) > 1 and len(videos) == 0:
            task_name = image_dirs[0].name or "images"
        elif len(images) == 1 and len(videos) == 0:
            task_name = images[0].stem
        else:
            task_name = "images"
        jobs.append({"type": "images", "paths": images, "name": task_name})

    root_out = args.out
    nested = len(jobs) > 1
    if root_out is None:
        if nested:
            root_out = Path.cwd() / "autolabel_out"
        elif jobs[0]["type"] == "video":
            root_out = jobs[0]["path"].parent / f"{jobs[0]['path'].stem}_autolabel"
        else:
            if len(jobs[0]["paths"]) == 1:
                root_out = jobs[0]["paths"][0].parent / f"{jobs[0]['paths'][0].stem}_autolabel"
            elif len(image_dirs) == 1:
                root_out = image_dirs[0] / "autolabel"
            else:
                root_out = Path.cwd() / "autolabel_images"

    if nested:
        root_out.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    used_job_names: set[str] = set()
    for job in jobs:
        job_name = _clean_name(job["name"])
        if nested:
            candidate = job_name
            counter = 2
            while candidate in used_job_names:
                candidate = f"{job_name}_{counter}"
                counter += 1
            used_job_names.add(candidate)
            out_dir = root_out / candidate
        else:
            out_dir = root_out
        _prepare_output_dir(out_dir, overwrite=args.overwrite)

        if job["type"] == "video":
            summary = _process_video(
                job["path"],
                out_dir,
                detector=detector,
                class_names=class_names,
                args=args,
                model_name=args.model,
            )
        else:
            summary = _process_images(
                job["paths"],
                out_dir,
                detector=detector,
                class_names=class_names,
                args=args,
                model_name=args.model,
                task_name=job_name,
            )
        summary["job"] = job_name
        summaries.append(summary)
        if not args.no_json:
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    print("\nDone:", flush=True)
    for summary in summaries:
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
