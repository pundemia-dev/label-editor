"""Video analysis: YOLO inference plus a tiny IoU/centre tracker.

The tracker is deliberately simple: it only has to keep identities stable
enough to draw a timeline and to highlight a target in the UI. It is not a
replacement for ByteTrack.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path
from typing import Callable

import cv2

Box = tuple[float, float, float, float]


class AnalysisCancelled(Exception):
    """Raised when the user cancels a running analysis."""


@dataclass(slots=True)
class Detection:
    track_id: int
    box: Box
    score: float
    cls: int
    name: str

    def scaled(self, factor: float) -> "Detection":
        if factor == 1.0:
            return self
        x1, y1, x2, y2 = self.box
        return Detection(
            self.track_id,
            (x1 * factor, y1 * factor, x2 * factor, y2 * factor),
            self.score,
            self.cls,
            self.name,
        )


@dataclass
class Track:
    track_id: int
    cls: int = 0
    name: str = ""
    frames: list[int] = field(default_factory=list)
    best_score: float = 0.0
    spans: list[tuple[float, float]] = field(default_factory=list)

    @property
    def first_frame(self) -> int:
        return self.frames[0] if self.frames else 0

    @property
    def last_frame(self) -> int:
        return self.frames[-1] if self.frames else 0


@dataclass
class Analysis:
    video_path: Path
    model_path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    conf: float
    imgsz: int
    frames: list[list[Detection]]
    tracks: dict[int, Track]
    elapsed: float

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    def detections_at(self, index: int) -> list[Detection]:
        if 0 <= index < len(self.frames):
            return self.frames[index]
        return []


# --------------------------------------------------------------------------
# model loading
# --------------------------------------------------------------------------

_MODELS: dict[str, object] = {}


def load_model(model_path: str | Path):
    """Load (and cache) an ultralytics model by absolute path."""
    key = str(Path(model_path).expanduser().resolve())
    model = _MODELS.get(key)
    if model is None:
        from ultralytics import YOLO

        model = YOLO(key)
        _MODELS[key] = model
    return model


# --------------------------------------------------------------------------
# tracker
# --------------------------------------------------------------------------


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _match_score(a: Box, b: Box, iou_thr: float = 0.2, max_dist: float = 1.6) -> float:
    """Higher is better; 0 means "do not match"."""
    iou = _iou(a, b)
    if iou >= iou_thr:
        return 1.0 + iou
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    diag = 0.5 * (hypot(a[2] - a[0], a[3] - a[1]) + hypot(b[2] - b[0], b[3] - b[1]))
    dist = hypot(acx - bcx, acy - bcy) / max(1.0, diag)
    if dist < max_dist:
        return 0.6 * (max_dist - dist) / max_dist
    return 0.0


class _Tracker:
    """Greedy IoU + centre-distance tracker with constant-velocity prediction."""

    def __init__(self, max_age: int = 25, iou_thr: float = 0.2, max_dist: float = 1.6):
        self.max_age = max_age
        self.iou_thr = iou_thr
        self.max_dist = max_dist
        self._state: dict[int, dict] = {}
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    @staticmethod
    def _shift(box: Box, vx: float, vy: float, dt: int) -> Box:
        return (box[0] + vx * dt, box[1] + vy * dt, box[2] + vx * dt, box[3] + vy * dt)

    def update(
        self,
        frame_index: int,
        boxes: list[Box],
        scores: list[float],
        classes: list[int],
        names: list[str],
    ) -> list[int]:
        active = [
            tid
            for tid, st in self._state.items()
            if frame_index - st["last_frame"] <= self.max_age
        ]

        pairs: list[tuple[float, int, int]] = []
        for det_i, box in enumerate(boxes):
            det_w = max(1.0, box[2] - box[0])
            det_h = max(1.0, box[3] - box[1])
            for tid in active:
                st = self._state[tid]
                dt = frame_index - st["last_frame"]
                predicted = self._shift(st["box"], st["vel"][0], st["vel"][1], dt)
                # reject wildly different sizes (two targets crossing)
                ref_w = max(1.0, predicted[2] - predicted[0])
                ref_h = max(1.0, predicted[3] - predicted[1])
                if max(det_w / ref_w, ref_w / det_w, det_h / ref_h, ref_h / det_h) > 4.0:
                    continue
                score = _match_score(box, predicted, self.iou_thr, self.max_dist)
                if score > 0:
                    pairs.append((score, det_i, tid))
        pairs.sort(key=lambda p: p[0], reverse=True)

        assigned: list[int | None] = [None] * len(boxes)
        used_dets: set[int] = set()
        used_tracks: set[int] = set()
        for _, det_i, tid in pairs:
            if det_i in used_dets or tid in used_tracks:
                continue
            used_dets.add(det_i)
            used_tracks.add(tid)
            assigned[det_i] = tid
            st = self._state[tid]
            old_cx = (st["box"][0] + st["box"][2]) / 2
            old_cy = (st["box"][1] + st["box"][3]) / 2
            new_cx = (boxes[det_i][0] + boxes[det_i][2]) / 2
            new_cy = (boxes[det_i][1] + boxes[det_i][3]) / 2
            dt = max(1, frame_index - st["last_frame"])
            vx, vy = (new_cx - old_cx) / dt, (new_cy - old_cy) / dt
            if st["has_vel"]:
                vx = 0.5 * st["vel"][0] + 0.5 * vx
                vy = 0.5 * st["vel"][1] + 0.5 * vy
            st["vel"] = (vx, vy)
            st["has_vel"] = True
            st["box"] = boxes[det_i]
            st["last_frame"] = frame_index

        for det_i, tid in enumerate(assigned):
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._state[tid] = {
                    "box": boxes[det_i],
                    "vel": (0.0, 0.0),
                    "has_vel": False,
                    "last_frame": frame_index,
                }
                self.tracks[tid] = Track(
                    track_id=tid, cls=classes[det_i], name=names[det_i]
                )
                assigned[det_i] = tid
            track = self.tracks[tid]
            track.frames.append(frame_index)
            track.best_score = max(track.best_score, scores[det_i])

        for tid in [t for t, st in self._state.items() if frame_index - st["last_frame"] > self.max_age]:
            del self._state[tid]

        return [int(t) for t in assigned]


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------


def _build_spans(frames: list[int], fps: float, gap_s: float = 0.4) -> list[tuple[float, float]]:
    """Merge frame hits into [start, end) seconds spans, bridging short gaps."""
    if not frames or fps <= 0:
        return []
    gap = max(1, int(round(gap_s * fps)))
    spans: list[tuple[float, float]] = []
    start = prev = frames[0]
    for frame in frames[1:]:
        if frame - prev <= gap:
            prev = frame
        else:
            spans.append((start / fps, (prev + 1) / fps))
            start = prev = frame
    spans.append((start / fps, (prev + 1) / fps))
    return spans


def analyze_video(
    video_path: str | Path,
    model_path: str | Path,
    conf: float = 0.3,
    imgsz: int = 960,
    min_hits: int = 3,
    device: str = "cpu",
    progress: Callable[[int, int], None] | None = None,
    cancel: threading.Event | None = None,
) -> Analysis:
    video_path = Path(video_path)
    model_path = Path(model_path).expanduser().resolve()

    model = load_model(model_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        tracker = _Tracker()
        frames: list[list[Detection]] = []
        started = time.monotonic()
        index = 0

        while True:
            if cancel is not None and cancel.is_set():
                raise AnalysisCancelled()
            ok, frame = cap.read()
            if not ok:
                break

            result = model.predict(
                frame,
                conf=conf,
                imgsz=imgsz,
                device=device,
                max_det=100,
                verbose=False,
            )[0]

            boxes: list[Box] = []
            scores: list[float] = []
            classes: list[int] = []
            names: list[str] = []
            raw = result.boxes
            if raw is not None and len(raw) > 0:
                xyxy = raw.xyxy.cpu().numpy()
                confs = raw.conf.cpu().numpy()
                clss = raw.cls.cpu().numpy().astype(int)
                for box, score, cls in zip(xyxy, confs, clss):
                    boxes.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
                    scores.append(float(score))
                    classes.append(int(cls))
                    names.append(str(result.names.get(int(cls), cls)))

            ids = tracker.update(index, boxes, scores, classes, names)
            frames.append(
                [
                    Detection(ids[i], boxes[i], scores[i], classes[i], names[i])
                    for i in range(len(boxes))
                ]
            )

            index += 1
            if width <= 0 or height <= 0:
                height, width = frame.shape[:2]
            if progress is not None:
                progress(index, max(total, index))

        if index == 0:
            raise RuntimeError("В видео не найдено ни одного кадра")

        # Drop flicker: tracks seen in fewer than `min_hits` frames.
        keep = {tid for tid, tr in tracker.tracks.items() if len(tr.frames) >= min_hits}
        for tid in [t for t in tracker.tracks if t not in keep]:
            del tracker.tracks[tid]
        for dets in frames:
            dets[:] = [d for d in dets if d.track_id in keep]

        for track in tracker.tracks.values():
            track.frames = [f for f in track.frames if f < index]
            track.spans = _build_spans(track.frames, fps)

        return Analysis(
            video_path=video_path,
            model_path=model_path,
            fps=fps,
            frame_count=index,
            width=width,
            height=height,
            conf=conf,
            imgsz=imgsz,
            frames=frames,
            tracks=tracker.tracks,
            elapsed=time.monotonic() - started,
        )
    finally:
        cap.release()
