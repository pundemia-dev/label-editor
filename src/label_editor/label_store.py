"""Data model and I/O for the auto-label editor.

The module is deliberately GUI-free: it is shared by the desktop editor,
can be unit-tested, and keeps all CVAT/YOLO writing compatible with
``label_editor.autolabel``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .autolabel import (
    Box,
    Detector,
    _clean_name,
    _clip_box,
    _iou,
    _lerp_box,
    _resolve_classes,
    _write_cvat_images,
    _write_cvat_video,
    _write_yolo_label,
)


@dataclass
class AnnBox:
    box: Box
    score: float = 1.0
    label: str = ""


@dataclass
class VideoTrack:
    track_id: int
    label: str = "bird"
    boxes: dict[int, AnnBox] = field(default_factory=dict)


@dataclass
class ImageEntry:
    path: Path
    out_stem: str
    cvat_name: str
    width: int
    height: int
    boxes: dict[int, AnnBox] = field(default_factory=dict)


@dataclass
class DetItem:
    box: Box
    score: float
    label: str


def ensure_classes(classes: list[str], labels: Iterable[str]) -> None:
    for label in labels:
        if label and label not in classes:
            classes.append(label)
    if not classes:
        classes.append("bird")


def _box_inside_roi(box: Box, roi: Box) -> bool:
    cx, cy = box.center
    return roi.x1 <= cx <= roi.x2 and roi.y1 <= cy <= roi.y2


def _match_score(old: Box, new: Box) -> float:
    iou = _iou(old, new)
    if iou >= 0.15:
        return 1.0 + iou
    ocx, ocy = old.center
    ncx, ncy = new.center
    diag = max(1.0, 0.5 * (math.hypot(old.width, old.height) + math.hypot(new.width, new.height)))
    dist = math.hypot(ocx - ncx, ocy - ncy) / diag
    if dist < 0.8:
        return 0.5 * (0.8 - dist) / 0.8
    return 0.0


def _best_detection(old: Box, detections: Sequence[DetItem], used: set[int]) -> int | None:
    best_index = None
    best_score = 0.0
    for index, det in enumerate(detections):
        if index in used:
            continue
        score = _match_score(old, det.box)
        if score > best_score:
            best_score = score
            best_index = index
    return best_index


_REANNOTATE_TARGETS = ("auto", "into", "new")


def _empty_stats() -> dict[str, int]:
    return {"added": 0, "updated": 0, "removed": 0, "skipped": 0}


def _update_video_box(
    track: VideoTrack,
    frame_index: int,
    det: DetItem,
    stats: dict[str, int],
) -> None:
    """Write ``det`` into an existing track box; count only real changes."""
    old = track.boxes[frame_index]
    new_label = det.label if det.label else track.label
    changed = old.box != det.box or old.score != det.score or track.label != new_label
    track.boxes[frame_index] = AnnBox(det.box, det.score)
    if det.label:
        track.label = det.label
    if changed:
        stats["updated"] += 1


def _update_image_box(
    boxes: dict[int, AnnBox],
    uid: int,
    det: DetItem,
    stats: dict[str, int],
) -> None:
    """Write ``det`` into an existing image box; count only real changes."""
    old = boxes[uid]
    changed = old.box != det.box or old.score != det.score or old.label != det.label
    boxes[uid] = AnnBox(det.box, det.score, det.label)
    if changed:
        stats["updated"] += 1


def reannotate_video(
    tracks: dict[int, VideoTrack],
    frame_index: int,
    roi: Box,
    detections: Sequence[DetItem],
    *,
    clear: bool,
    selected: int | None,
    target: str = "auto",
) -> tuple[int | None, dict[str, int]]:
    """Re-label one video frame inside ``roi``.

    ``target`` selects how the result is applied:

    * ``"auto"`` - legacy behaviour: match existing boxes, replace the ones in
      the ROI (``clear``) and add every unmatched detection as a new track.
    * ``"into"`` - update only existing tracks whose box centre is in the ROI;
      never create tracks.  The selected track is matched first and protected
      from deletion when no detection corresponds to it.
    * ``"new"`` - create tracks only from detections that do not match any
      existing box on the frame; existing tracks are not updated (they are
      removed only when ``clear`` is true, the selected one included).

    Stats always contain ``added``, ``updated``, ``removed`` and ``skipped``.
    """
    if target not in _REANNOTATE_TARGETS:
        raise ValueError(f"unknown reannotate target: {target!r}")
    stats = _empty_stats()

    if target == "auto":
        if clear:
            affected = {
                tid
                for tid, track in tracks.items()
                if (ann := track.boxes.get(frame_index)) is not None
                and _box_inside_roi(ann.box, roi)
            }
            used: set[int] = set()
            matched_old: set[int] = set()
            next_id = max(tracks.keys(), default=-1) + 1

            # Selected track gets first pick of the new detections.
            if selected is not None and selected in affected:
                old_box = tracks[selected].boxes[frame_index].box
                index = _best_detection(old_box, detections, used)
                if index is not None:
                    det = detections[index]
                    used.add(index)
                    matched_old.add(selected)
                    tracks[selected].boxes[frame_index] = AnnBox(det.box, det.score)
                    if det.label:
                        tracks[selected].label = det.label
                    stats["updated"] += 1
                else:
                    matched_old.add(selected)

            # Match the remaining old boxes against the remaining detections.
            pairs: list[tuple[float, int, int]] = []
            for tid in affected:
                if tid in matched_old:
                    continue
                old_box = tracks[tid].boxes[frame_index].box
                for index, det in enumerate(detections):
                    if index in used:
                        continue
                    score = _match_score(old_box, det.box)
                    if score > 0:
                        pairs.append((score, tid, index))
            pairs.sort(reverse=True)
            for _score, tid, index in pairs:
                if tid in matched_old or index in used:
                    continue
                det = detections[index]
                used.add(index)
                matched_old.add(tid)
                tracks[tid].boxes[frame_index] = AnnBox(det.box, det.score)
                if det.label:
                    tracks[tid].label = det.label
                stats["updated"] += 1

            # Remove old boxes in the ROI that did not survive.
            for tid in list(affected):
                if tid in matched_old:
                    continue
                track = tracks.get(tid)
                if track is None:
                    continue
                track.boxes.pop(frame_index, None)
                stats["removed"] += 1
                if not track.boxes:
                    del tracks[tid]
                    if selected == tid:
                        selected = None

            # Everything left is a new track.
            for index, det in enumerate(detections):
                if index in used:
                    continue
                track = VideoTrack(next_id, det.label or "bird", {frame_index: AnnBox(det.box, det.score)})
                tracks[next_id] = track
                next_id += 1
                stats["added"] += 1
        else:
            next_id = max(tracks.keys(), default=-1) + 1
            existing = [
                track.boxes[frame_index].box
                for track in tracks.values()
                if frame_index in track.boxes
            ]
            for det in detections:
                if any(_match_score(old_box, det.box) > 0.0 for old_box in existing):
                    continue
                tracks[next_id] = VideoTrack(
                    next_id, det.label or "bird", {frame_index: AnnBox(det.box, det.score)}
                )
                existing.append(det.box)
                next_id += 1
                stats["added"] += 1

        if selected is not None and selected not in tracks:
            selected = None
        return selected, stats

    if target == "into":
        affected = {
            tid
            for tid, track in tracks.items()
            if (ann := track.boxes.get(frame_index)) is not None
            and _box_inside_roi(ann.box, roi)
        }
        used: set[int] = set()
        matched_old: set[int] = set()

        # Selected track gets first pick; unmatched selected is protected.
        if selected is not None and selected in affected:
            old_box = tracks[selected].boxes[frame_index].box
            index = _best_detection(old_box, detections, used)
            if index is not None:
                det = detections[index]
                used.add(index)
                matched_old.add(selected)
                _update_video_box(tracks[selected], frame_index, det, stats)
            else:
                matched_old.add(selected)

        # Match the remaining old boxes against the remaining detections.
        pairs: list[tuple[float, int, int]] = []
        for tid in affected:
            if tid in matched_old:
                continue
            old_box = tracks[tid].boxes[frame_index].box
            for index, det in enumerate(detections):
                if index in used:
                    continue
                score = _match_score(old_box, det.box)
                if score > 0:
                    pairs.append((score, tid, index))
        pairs.sort(reverse=True)
        for _score, tid, index in pairs:
            if tid in matched_old or index in used:
                continue
            det = detections[index]
            used.add(index)
            matched_old.add(tid)
            _update_video_box(tracks[tid], frame_index, det, stats)

        if clear:
            for tid in list(affected):
                if tid in matched_old:
                    continue
                track = tracks.get(tid)
                if track is None:
                    continue
                track.boxes.pop(frame_index, None)
                stats["removed"] += 1
                if not track.boxes:
                    del tracks[tid]

        stats["skipped"] = sum(1 for index in range(len(detections)) if index not in used)
        if selected is not None and selected not in tracks:
            selected = None
        return selected, stats

    # target == "new": remove old boxes in the ROI (selected not protected),
    # then create tracks only for detections that match nothing on the frame.
    next_id = max(tracks.keys(), default=-1) + 1
    if clear:
        affected = {
            tid
            for tid, track in tracks.items()
            if (ann := track.boxes.get(frame_index)) is not None
            and _box_inside_roi(ann.box, roi)
        }
        for tid in sorted(affected):
            track = tracks.get(tid)
            if track is None:
                continue
            track.boxes.pop(frame_index, None)
            stats["removed"] += 1
            if selected == tid:
                selected = None
            if not track.boxes:
                del tracks[tid]

    existing = [
        track.boxes[frame_index].box
        for track in tracks.values()
        if frame_index in track.boxes
    ]
    for det in detections:
        if any(_match_score(old_box, det.box) > 0.0 for old_box in existing):
            stats["skipped"] += 1
            continue
        tracks[next_id] = VideoTrack(
            next_id, det.label or "bird", {frame_index: AnnBox(det.box, det.score)}
        )
        existing.append(det.box)
        next_id += 1
        stats["added"] += 1

    if selected is not None and selected not in tracks:
        selected = None
    return selected, stats


def reannotate_image_boxes(
    boxes: dict[int, AnnBox],
    roi: Box,
    detections: Sequence[DetItem],
    *,
    clear: bool,
    selected: int | None,
    target: str = "auto",
) -> tuple[int | None, dict[str, int]]:
    """Re-label still-image boxes inside ``roi``; see :func:`reannotate_video`."""
    if target not in _REANNOTATE_TARGETS:
        raise ValueError(f"unknown reannotate target: {target!r}")
    stats = _empty_stats()

    if target == "auto":
        if clear:
            affected = {
                uid for uid, ann in boxes.items() if _box_inside_roi(ann.box, roi)
            }
            used: set[int] = set()
            matched_old: set[int] = set()
            next_id = max(boxes.keys(), default=0) + 1

            if selected is not None and selected in affected:
                old_box = boxes[selected].box
                index = _best_detection(old_box, detections, used)
                if index is not None:
                    det = detections[index]
                    used.add(index)
                    matched_old.add(selected)
                    boxes[selected] = AnnBox(det.box, det.score, det.label)
                    stats["updated"] += 1
                else:
                    matched_old.add(selected)

            pairs: list[tuple[float, int, int]] = []
            for uid in affected:
                if uid in matched_old:
                    continue
                for index, det in enumerate(detections):
                    if index in used:
                        continue
                    score = _match_score(boxes[uid].box, det.box)
                    if score > 0:
                        pairs.append((score, uid, index))
            pairs.sort(reverse=True)
            for _score, uid, index in pairs:
                if uid in matched_old or index in used:
                    continue
                det = detections[index]
                used.add(index)
                matched_old.add(uid)
                boxes[uid] = AnnBox(det.box, det.score, det.label)
                stats["updated"] += 1

            for uid in list(affected):
                if uid in matched_old:
                    continue
                boxes.pop(uid, None)
                stats["removed"] += 1

            for index, det in enumerate(detections):
                if index in used:
                    continue
                boxes[next_id] = AnnBox(det.box, det.score, det.label)
                next_id += 1
                stats["added"] += 1
        else:
            next_id = max(boxes.keys(), default=0) + 1
            existing = [ann.box for ann in boxes.values()]
            for det in detections:
                if any(_match_score(old_box, det.box) > 0.0 for old_box in existing):
                    continue
                boxes[next_id] = AnnBox(det.box, det.score, det.label)
                existing.append(det.box)
                next_id += 1
                stats["added"] += 1

        if selected is not None and selected not in boxes:
            selected = None
        return selected, stats

    if target == "into":
        affected = {
            uid for uid, ann in boxes.items() if _box_inside_roi(ann.box, roi)
        }
        used: set[int] = set()
        matched_old: set[int] = set()

        if selected is not None and selected in affected:
            old_box = boxes[selected].box
            index = _best_detection(old_box, detections, used)
            if index is not None:
                det = detections[index]
                used.add(index)
                matched_old.add(selected)
                _update_image_box(boxes, selected, det, stats)
            else:
                matched_old.add(selected)

        pairs: list[tuple[float, int, int]] = []
        for uid in affected:
            if uid in matched_old:
                continue
            for index, det in enumerate(detections):
                if index in used:
                    continue
                score = _match_score(boxes[uid].box, det.box)
                if score > 0:
                    pairs.append((score, uid, index))
        pairs.sort(reverse=True)
        for _score, uid, index in pairs:
            if uid in matched_old or index in used:
                continue
            det = detections[index]
            used.add(index)
            matched_old.add(uid)
            _update_image_box(boxes, uid, det, stats)

        if clear:
            for uid in list(affected):
                if uid in matched_old:
                    continue
                boxes.pop(uid, None)
                stats["removed"] += 1

        stats["skipped"] = sum(1 for index in range(len(detections)) if index not in used)
        if selected is not None and selected not in boxes:
            selected = None
        return selected, stats

    # target == "new"
    next_id = max(boxes.keys(), default=0) + 1
    if clear:
        affected = {
            uid for uid, ann in boxes.items() if _box_inside_roi(ann.box, roi)
        }
        for uid in affected:
            boxes.pop(uid, None)
            stats["removed"] += 1

    existing = [ann.box for ann in boxes.values()]
    for det in detections:
        if any(_match_score(old_box, det.box) > 0.0 for old_box in existing):
            stats["skipped"] += 1
            continue
        boxes[next_id] = AnnBox(det.box, det.score, det.label)
        existing.append(det.box)
        next_id += 1
        stats["added"] += 1

    if selected is not None and selected not in boxes:
        selected = None
    return selected, stats


def fill_track_gaps(track: VideoTrack) -> bool:
    """Linearly interpolate boxes between consecutive keyframes of a track."""
    frames = sorted(track.boxes)
    changed = False
    for left, right in zip(frames, frames[1:]):
        if right - left <= 1:
            continue
        a = track.boxes[left]
        b = track.boxes[right]
        for frame in range(left + 1, right):
            t = (frame - left) / (right - left)
            box = _lerp_box(a.box, b.box, t)
            score = a.score + (b.score - a.score) * t
            track.boxes[frame] = AnnBox(box, score)
            changed = True
    return changed


# --------------------------------------------------------------------------
# reading annotations
# --------------------------------------------------------------------------


def _read_cvat_video(path: Path) -> tuple[dict[int, VideoTrack], list[str]]:
    root = ET.parse(path).getroot()
    if root.findall("image") and not root.findall("track"):
        raise ValueError("это разметка изображений, а не видео")
    task = root.find("meta/task")
    classes: list[str] = []
    if task is not None:
        for label in task.findall("labels/label"):
            name = label.findtext("name")
            if name:
                classes.append(name)
    tracks: dict[int, VideoTrack] = {}
    for track_el in root.findall("track"):
        try:
            track_id = int(track_el.get("id", "0"))
        except ValueError:
            continue
        label = track_el.get("label") or "bird"
        track = VideoTrack(track_id, label)
        for box_el in track_el.findall("box"):
            if box_el.get("outside", "0") == "1":
                continue
            try:
                frame = int(box_el.get("frame", "-1"))
                box = Box(
                    float(box_el.get("xtl", "0")),
                    float(box_el.get("ytl", "0")),
                    float(box_el.get("xbr", "0")),
                    float(box_el.get("ybr", "0")),
                )
            except (TypeError, ValueError):
                continue
            if frame < 0 or box.x2 <= box.x1 or box.y2 <= box.y1:
                continue
            track.boxes[frame] = AnnBox(box, 1.0)
        if track.boxes:
            tracks[track_id] = track
            ensure_classes(classes, [label])
    return tracks, classes


def _read_cvat_images(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    root = ET.parse(path).getroot()
    if root.findall("track") and not root.findall("image"):
        raise ValueError("это разметка видео, а не изображений")
    task = root.find("meta/task")
    classes: list[str] = []
    if task is not None:
        for label in task.findall("labels/label"):
            name = label.findtext("name")
            if name:
                classes.append(name)
    records: list[dict[str, Any]] = []
    for image_el in root.findall("image"):
        record: dict[str, Any] = {
            "name": image_el.get("name", ""),
            "source": None,
            "boxes": [],
        }
        for box_el in image_el.findall("box"):
            try:
                box = Box(
                    float(box_el.get("xtl", "0")),
                    float(box_el.get("ytl", "0")),
                    float(box_el.get("xbr", "0")),
                    float(box_el.get("ybr", "0")),
                )
            except (TypeError, ValueError):
                continue
            if box.x2 <= box.x1 or box.y2 <= box.y1:
                continue
            label = box_el.get("label") or "bird"
            record["boxes"].append((label, box, 1.0))
            ensure_classes(classes, [label])
        records.append(record)
    return records, classes


def _read_tracks_json(path: Path) -> tuple[dict[int, VideoTrack], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ожидается JSON-объект с разметкой видео")
    if data.get("task") == "images":
        raise ValueError("это разметка изображений, а не видео")
    classes = [str(value) for value in data.get("classes", []) or []]
    tracks: dict[int, VideoTrack] = {}
    for meta in data.get("tracks", []) or []:
        try:
            track_id = int(meta.get("id"))
        except (TypeError, ValueError):
            continue
        label = str(meta.get("label") or "bird")
        tracks[track_id] = VideoTrack(track_id, label)
        ensure_classes(classes, [label])

    frame_entries = data.get("frame_boxes", [])
    iterable: list[tuple[int, list[dict[str, Any]]]] = []
    if isinstance(frame_entries, list):
        for entry in frame_entries:
            if not isinstance(entry, dict):
                continue
            try:
                frame = int(entry.get("frame"))
            except (TypeError, ValueError):
                continue
            iterable.append((frame, entry.get("boxes", []) or []))
    elif isinstance(frame_entries, dict):
        for key, boxes in frame_entries.items():
            try:
                frame = int(key)
            except (TypeError, ValueError):
                continue
            iterable.append((frame, boxes or []))

    for frame, boxes in iterable:
        for box_data in boxes:
            try:
                track_id = int(box_data.get("track_id"))
                box = Box(
                    float(box_data.get("x1")),
                    float(box_data.get("y1")),
                    float(box_data.get("x2")),
                    float(box_data.get("y2")),
                )
                score = float(box_data.get("conf", box_data.get("score", 1.0)))
            except (TypeError, ValueError):
                continue
            if frame < 0 or box.x2 <= box.x1 or box.y2 <= box.y1:
                continue
            label = str(box_data.get("label") or "bird")
            track = tracks.get(track_id)
            if track is None:
                track = VideoTrack(track_id, label)
                tracks[track_id] = track
            track.boxes[frame] = AnnBox(box, score)
            ensure_classes(classes, [label])
    return tracks, classes


def _read_detections_json(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ожидается JSON-объект с разметкой изображений")
    if data.get("task") == "video":
        raise ValueError("это разметка видео, а не изображений")
    classes = [str(value) for value in data.get("classes", []) or []]
    records: list[dict[str, Any]] = []
    for image in data.get("images", []) or []:
        if not isinstance(image, dict):
            continue
        source = image.get("source")
        name = image.get("name") or (Path(source).name if source else "")
        boxes: list[tuple[str, Box, float]] = []
        for det in image.get("detections", []) or []:
            try:
                box = Box(
                    float(det.get("x1")),
                    float(det.get("y1")),
                    float(det.get("x2")),
                    float(det.get("y2")),
                )
                score = float(det.get("conf", det.get("score", 1.0)))
            except (TypeError, ValueError):
                continue
            if box.x2 <= box.x1 or box.y2 <= box.y1:
                continue
            label = str(det.get("label") or "bird")
            boxes.append((label, box, score))
            ensure_classes(classes, [label])
        records.append({"name": str(name), "source": source, "boxes": boxes})
    return records, classes


def load_video_annotations(path: Path, frame_count: int) -> tuple[dict[int, VideoTrack], list[str]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        tracks, classes = _read_tracks_json(path)
    elif suffix == ".xml":
        tracks, classes = _read_cvat_video(path)
    else:
        raise ValueError(f"неподдерживаемый формат разметки: {path.name}")
    for track in tracks.values():
        track.boxes = {
            frame: ann for frame, ann in track.boxes.items() if 0 <= frame < frame_count
        }
    tracks = {tid: track for tid, track in tracks.items() if track.boxes}
    ensure_classes(classes, (track.label for track in tracks.values()))
    return tracks, classes


def load_image_records(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _read_detections_json(path)
    if suffix == ".xml":
        return _read_cvat_images(path)
    raise ValueError(f"неподдерживаемый формат разметки: {path.name}")


def apply_image_records(
    entries: Sequence[ImageEntry],
    records: Sequence[dict[str, Any]],
) -> int:
    """Match JSON/XML image records to entries and replace their boxes."""
    by_resolved: dict[Path, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    by_stem: dict[str, dict[str, Any]] = {}
    for record in records:
        source = record.get("source")
        if source:
            try:
                by_resolved[Path(str(source)).expanduser().resolve()] = record
            except OSError:
                pass
            by_stem.setdefault(Path(str(source)).stem, record)
        name = str(record.get("name") or "")
        if name:
            by_name[name] = record
            by_name[Path(name).name] = record
            by_stem.setdefault(Path(name).stem, record)

    matched = 0
    used: set[int] = set()
    for entry in entries:
        record = None
        try:
            record = by_resolved.get(entry.path.expanduser().resolve())
        except OSError:
            pass
        if record is None:
            record = by_name.get(entry.cvat_name) or by_name.get(entry.path.name)
        if record is None:
            record = by_stem.get(entry.path.stem)
        if record is None or id(record) in used:
            continue
        used.add(id(record))
        entry.boxes.clear()
        next_id = max(entry.boxes, default=0) + 1
        for label, box, score in record["boxes"]:
            entry.boxes[next_id] = AnnBox(box, score, label)
            next_id += 1
        matched += 1
    return matched


# --------------------------------------------------------------------------
# region detection
# --------------------------------------------------------------------------

_MODELS: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def _load_model(path: str | Path) -> Any:
    key = str(Path(path).expanduser().resolve())
    with _MODEL_LOCK:
        model = _MODELS.get(key)
        if model is None:
            from ultralytics import YOLO

            model = YOLO(key)
            _MODELS[key] = model
        return model


SAM_MODELS = {
    "MobileSAM": "mobile_sam.pt",
    "SAM 2.1 Tiny": "sam2.1_t.pt",
    "SAM 2.1 Small": "sam2.1_s.pt",
    "SAM 2.1 Base+": "sam2.1_b.pt",
    "SAM 2.1 Large": "sam2.1_l.pt",
}


def inference_device() -> str:
    """Pick a GPU-capable PyTorch device automatically.

    ``OBJ_DETECT_DEVICE`` overrides the choice (for example ``cpu`` or
    ``cuda:0``). CUDA also covers ROCm builds: they expose the same API.
    """
    requested = os.environ.get("OBJ_DETECT_DEVICE", "").strip()
    if requested:
        if (requested.lower().startswith("cuda") or requested.isdigit()) and not _cuda():
            return "cpu"
        if requested.lower().startswith("mps") and not _mps():
            return "cpu"
        return requested
    return gpu_device() or "cpu"


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _mps() -> bool:
    try:
        import torch

        return bool(torch.backends.mps.is_available() and torch.backends.mps.is_built())
    except Exception:
        return False


def gpu_device() -> str | None:
    """Return the available PyTorch GPU device name (CUDA/ROCm or Metal)."""
    if _cuda():
        return "cuda"
    if _mps():
        return "mps"
    return None


def gpu_available() -> bool:
    """Whether PyTorch can use a CUDA/ROCm or Metal/MPS GPU in this process."""
    return gpu_device() is not None


_sam_lock = threading.Lock()
_sam_models: dict[str, tuple[str, Any]] = {}


def release_model_caches() -> None:
    """Drop cached YOLO/SAM models and release GPU memory if possible.

    Used before a full-video auto-label subprocess so that the parent window
    does not keep old model weights on a small GPU while the child works.
    """
    with _MODEL_LOCK:
        _MODELS.clear()
    with _sam_lock:
        _sam_models.clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _sam(model: str, device: str):
    from ultralytics import SAM

    with _sam_lock:
        cached = _sam_models.get(device)
        if cached is not None and cached[0] == model:
            return cached[1]
    instance = SAM(str(Path(__file__).resolve().parents[2] / SAM_MODELS[model]))
    with _sam_lock:
        _sam_models[device] = (model, instance)
    return instance


def refine_box(
    frame: Any,
    box: Box,
    model: str = "MobileSAM",
    device: str | None = None,
) -> Box | None:
    """Prompt SAM on a local crop so tiny birds retain enough detail."""
    import cv2

    h, w = frame.shape[:2]
    pad = max(32, math.ceil(max(box.width, box.height)))
    x1, y1, x2, y2 = box.as_tuple()
    left, top = max(0, int(x1) - pad), max(0, int(y1) - pad)
    crop = frame[top:min(h, math.ceil(y2) + pad), left:min(w, math.ceil(x2) + pad)]
    prompt = [x1 - left, y1 - top, x2 - left, y2 - top]
    target_device = device or inference_device()
    result = _sam(model, target_device).predict(
        crop,
        bboxes=[prompt],
        device=target_device,
        verbose=False,
    )[0]
    if result.masks is None or not len(result.masks):
        return None
    mask = (result.masks.data[0].cpu().numpy() > 0.5).astype('uint8')
    if mask.shape != crop.shape[:2]:
        raise ValueError("Размер маски не совпадает с размером области")
    # Ignore detached specks and neighbouring birds. Rank by foreground inside prompt.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    a, b, c, d = prompt
    inside = labels[int(b):math.ceil(d), int(a):math.ceil(c)]
    best, overlap = None, 0
    for i, (x, y, width, height, area) in enumerate(stats[1:].tolist(), 1):
        if min(width, height) < 2 or area < 4:
            continue
        candidate = Box(left + x, top + y, left + x + width, top + y + height)
        if _iou(candidate, box) < 0.15:
            continue
        count = int((inside == i).sum())
        if count > overlap:
            best, overlap = candidate, count
    return best


def detect_region(
    frame: Any,
    roi: Box,
    *,
    model_path: str | Path,
    class_spec: str,
    conf: float,
    imgsz: int,
    device: str | None = None,
) -> list[DetItem]:
    """Run the detector on the full frame and return boxes centered in ``roi``.

    Cropping a small region removes the context the detector was trained on
    and makes tiny objects much harder to find.  Running on the full frame and
    filtering by ROI keeps the context while still limiting the result to the
    selected area.
    """
    model = _load_model(model_path)
    input_ids, input_to_local, class_names = _resolve_classes(model, class_spec or "bird")
    detector = Detector(
        model,
        input_to_local,
        input_ids,
        conf=conf,
        image_conf=conf,
        imgsz=imgsz,
        device=device or inference_device(),
        iou=0.5,
        dedup_iou=0.5,
        max_det=300,
        tile_size=0,
        tile_overlap=0.25,
        tile_nms_iou=0.5,
    )
    if roi.x2 <= roi.x1 or roi.y2 <= roi.y1:
        return []
    if frame.size == 0:
        return []
    raw = detector.detect(frame, conf=conf)
    result: list[DetItem] = []
    for det in raw:
        box = det.box
        if not _box_inside_roi(box, roi):
            continue
        label = class_names[det.cls] if 0 <= det.cls < len(class_names) else str(det.cls)
        result.append(DetItem(box, det.score, label))
    return result


# --------------------------------------------------------------------------
# writing annotations
# --------------------------------------------------------------------------


def _write_classes(out_dir: Path, classes: Sequence[str]) -> None:
    (out_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")


def save_video_annotations(
    out_dir: str | Path,
    *,
    video_path: Path,
    width: int,
    height: int,
    fps: float,
    frame_count: int,
    tracks: dict[int, VideoTrack],
    classes: list[str],
) -> dict[str, Any]:
    """Write CVAT video XML, per-frame YOLO labels, CSV and JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ensure_classes(classes, (track.label for track in tracks.values()))
    frame_boxes: dict[int, list[dict[str, Any]]] = {}
    track_meta: list[dict[str, Any]] = []
    for track_id, track in sorted(tracks.items()):
        label = track.label or "bird"
        ensure_classes(classes, [label])
        class_id = classes.index(label)
        frames = sorted(frame for frame in track.boxes if 0 <= frame < frame_count)
        if not frames:
            continue
        clipped: list[tuple[int, AnnBox, Box]] = []
        for frame in frames:
            ann = track.boxes[frame]
            box = _clip_box(ann.box, width, height)
            clipped.append((frame, ann, box))
            frame_boxes.setdefault(frame, []).append(
                {
                    "track_id": int(track_id),
                    "label": label,
                    "cls": class_id,
                    "x1": box.x1,
                    "y1": box.y1,
                    "x2": box.x2,
                    "y2": box.y2,
                    "score": ann.score,
                    "interpolated": False,
                }
            )
        track_meta.append(
            {
                "id": int(track_id),
                "cls": class_id,
                "start_frame": frames[0],
                "end_frame": frames[-1],
                "frames": len(clipped),
                "hits": len(clipped),
                "mean_conf": statistics.mean(ann.score for _frame, ann, _box in clipped),
            }
        )

    _write_cvat_video(
        out / "annotations" / f"{video_path.stem}.xml",
        video_name=video_path.name,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        class_names=classes,
        frame_boxes=frame_boxes,
        track_meta=track_meta,
    )

    for frame in range(frame_count):
        _write_yolo_label(
            out / "labels" / f"{frame:06d}.txt",
            frame_boxes.get(frame, []),
            width,
            height,
        )
    _write_classes(out, classes)

    with (out / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["frame", "track_id", "label", "x1", "y1", "x2", "y2", "conf", "interpolated"]
        )
        for frame in range(frame_count):
            for box in frame_boxes.get(frame, []):
                writer.writerow(
                    [
                        frame,
                        box["track_id"],
                        box["label"],
                        f"{box['x1']:.2f}",
                        f"{box['y1']:.2f}",
                        f"{box['x2']:.2f}",
                        f"{box['y2']:.2f}",
                        f"{box['score']:.4f}",
                        0,
                    ]
                )

    payload = {
        "task": "video",
        "source": str(video_path),
        "name": video_path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frame_count,
        "classes": classes,
        "tracks": track_meta,
        "frame_boxes": [
            {
                "frame": frame,
                "boxes": [
                    {
                        "track_id": int(box["track_id"]),
                        "label": box["label"],
                        "x1": round(float(box["x1"]), 2),
                        "y1": round(float(box["y1"]), 2),
                        "x2": round(float(box["x2"]), 2),
                        "y2": round(float(box["y2"]), 2),
                        "conf": round(float(box["score"]), 4),
                        "interpolated": False,
                    }
                    for box in frame_boxes.get(frame, [])
                ],
            }
            for frame in range(frame_count)
        ],
        "summary": {
            "tracks": len(track_meta),
            "boxes": sum(len(boxes) for boxes in frame_boxes.values()),
            "frames_with_boxes": len(frame_boxes),
        },
    }
    (out / "tracks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "type": "video",
                "source": str(video_path),
                "out": str(out),
                "frames": frame_count,
                "fps": fps,
                "width": width,
                "height": height,
                "tracks": len(track_meta),
                "boxes": payload["summary"]["boxes"],
                "frames_with_boxes": payload["summary"]["frames_with_boxes"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return payload["summary"]


def save_image_annotations(
    out_dir: str | Path,
    *,
    task_name: str,
    entries: Sequence[ImageEntry],
    classes: list[str],
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_labels: list[str] = []
    for entry in entries:
        all_labels.extend(ann.label for ann in entry.boxes.values())
    ensure_classes(classes, all_labels)

    cvat_images: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    total_boxes = 0
    with (out / "detections.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "label", "x1", "y1", "x2", "y2", "conf"])
        for entry in entries:
            detections_for_cvat: list[dict[str, Any]] = []
            detections_for_json: list[dict[str, Any]] = []
            boxes_for_yolo: list[dict[str, Any]] = []
            for uid, ann in sorted(entry.boxes.items()):
                label = ann.label or "bird"
                ensure_classes(classes, [label])
                class_id = classes.index(label)
                box = _clip_box(ann.box, entry.width, entry.height)
                item = {
                    "uid": uid,
                    "label": label,
                    "cls": class_id,
                    "x1": box.x1,
                    "y1": box.y1,
                    "x2": box.x2,
                    "y2": box.y2,
                    "score": ann.score,
                }
                detections_for_cvat.append({"cls": class_id, "x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2})
                detections_for_json.append(
                    {
                        "label": label,
                        "x1": round(float(box.x1), 2),
                        "y1": round(float(box.y1), 2),
                        "x2": round(float(box.x2), 2),
                        "y2": round(float(box.y2), 2),
                        "conf": round(float(ann.score), 4),
                    }
                )
                boxes_for_yolo.append(item)
                writer.writerow(
                    [
                        entry.cvat_name,
                        label,
                        f"{box.x1:.2f}",
                        f"{box.y1:.2f}",
                        f"{box.x2:.2f}",
                        f"{box.y2:.2f}",
                        f"{ann.score:.4f}",
                    ]
                )
                total_boxes += 1
            _write_yolo_label(
                out / "labels" / f"{entry.out_stem}.txt",
                boxes_for_yolo,
                entry.width,
                entry.height,
            )
            cvat_images.append(
                {
                    "cvat_name": entry.cvat_name,
                    "width": entry.width,
                    "height": entry.height,
                    "detections": detections_for_cvat,
                }
            )
            records.append(
                {
                    "source": str(entry.path),
                    "name": entry.cvat_name,
                    "width": entry.width,
                    "height": entry.height,
                    "detections": detections_for_json,
                }
            )

    _write_cvat_images(
        out / "annotations" / f"{_clean_name(task_name)}.xml",
        task_name=task_name,
        class_names=classes,
        images=cvat_images,
    )
    _write_classes(out, classes)
    payload = {
        "task": "images",
        "name": task_name,
        "classes": classes,
        "images": records,
        "summary": {
            "images": len(records),
            "boxes": total_boxes,
            "images_with_boxes": sum(1 for image in records if image["detections"]),
        },
    }
    (out / "detections.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "type": "images",
                "out": str(out),
                "images": len(records),
                "boxes": total_boxes,
                "images_with_boxes": payload["summary"]["images_with_boxes"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return payload["summary"]
