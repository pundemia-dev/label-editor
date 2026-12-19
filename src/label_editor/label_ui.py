"""CustomTkinter editor for auto-label results (videos and images).

Run:

    uv run label-editor input.mp4
    uv run label-editor photo.jpg
    uv run label-editor photos --labels .../annotations/foo.xml
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import cv2
import customtkinter as ctk
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox

from .autolabel import Box, IMAGE_EXTS, VIDEO_EXTS, _clean_name
from .keymap import ACTION_BY_ID, ACTIONS, Keymap
from .label_store import (
    AnnBox,
    ImageEntry,
    VideoTrack,
    apply_image_records,
    detect_region,
    refine_box,
    SAM_MODELS,
    gpu_available,
    gpu_device,
    inference_device,
    ensure_classes,
    fill_track_gaps,
    load_image_records,
    load_video_annotations,
    release_model_caches,
    reannotate_image_boxes,
    reannotate_video,
    save_image_annotations,
    save_video_annotations,
)
from .settings import (
    Settings,
    discover_user_models,
    load_model_presets,
    load_settings,
    save_settings,
)
from .ui.analysis import Track, _build_spans
from .ui.autolabel_dialog import FullVideoDialog
from .ui.draw import color_for
from .ui.help_dialog import HelpDialog
from .ui.settings_dialog import SettingsDialog
from .ui.timeline import Timeline, fmt_time
from .ui.tooltip import TooltipManager
from .ui.wheel import bind_wheel


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "yolo26m.pt"
_AUTOLABEL_PROGRESS_RE = re.compile(
    r"^\s*(\d+)\s+frames,\s+(\d+)\s+keyframes,\s+([\d.]+)\s+fps"
)
YOLO_MODELS = [
    "yolo26n.pt",
    "yolo26s.pt",
    "yolo26m.pt",
    "yolo26l.pt",
    "yolo26x.pt",
]


def _class_values(classes: list[str]) -> list[str]:
    return list(classes) or ["bird"]

BG = "#0f1115"
PANEL = "#171a21"
PANEL_2 = "#222731"
MUTED = "#8b93a3"
ACCENT = "#2f6fed"
SELECTED = "#ff3b30"

MEDIA_TYPES = [
    (
        "Видео и фото",
        "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff",
    ),
    ("Видео", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),
    ("Фото", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
    ("Все файлы", "*.*"),
]
LABEL_TYPES = [
    ("Разметка", "*.json *.xml"),
    ("JSON", "*.json"),
    ("CVAT XML", "*.xml"),
    ("Все файлы", "*.*"),
]


def _first_existing(candidates: Sequence[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_video_labels(video: Path) -> Path | None:
    root = video.parent / f"{video.stem}_autolabel"
    return _first_existing(
        [
            root / "tracks.json",
            root / "annotations" / f"{video.stem}.xml",
            video.parent / "annotations" / f"{video.stem}.xml",
        ]
    )


def _find_image_labels(image: Path) -> Path | None:
    root = image.parent / f"{image.stem}_autolabel"
    return _first_existing(
        [
            root / "detections.json",
            root / "annotations" / f"{image.stem}.xml",
            root / "annotations" / f"{_clean_name(image.stem)}.xml",
        ]
    )


def _find_folder_labels(folder: Path) -> Path | None:
    roots = [folder / "autolabel", folder, folder.parent / f"{folder.name}_autolabel"]
    candidates: list[Path] = []
    for root in roots:
        candidates.extend(
            [
                root / "detections.json",
                root / "annotations" / f"{_clean_name(folder.name)}.xml",
                root / "annotations" / f"{folder.name}.xml",
            ]
        )
    return _first_existing(candidates)


def _labels_root(path: Path) -> Path:
    if path.parent.name == "annotations":
        return path.parent.parent
    return path.parent


def _image_files(directory: Path) -> list[Path]:
    return sorted(
        child for child in directory.iterdir() if child.is_file() and child.suffix.lower() in IMAGE_EXTS
    )


def _read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return int(image.width), int(image.height)


def _safe_stem(stem: str) -> str:
    return stem or "image"


def _format_eta(seconds: float) -> str:
    value = max(0, int(round(seconds)))
    hours, value = divmod(value, 3600)
    minutes, value = divmod(value, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{value:02d}"
    if minutes:
        return f"{minutes}:{value:02d}"
    return f"{value} с"


class App(ctk.CTk):
    def __init__(self) -> None:
        ctk.set_appearance_mode("dark")
        super().__init__(fg_color=BG)
        self.title("Label Editor")
        self.geometry("1600x1000")
        self.minsize(1200, 800)

        self.mode: str | None = None  # "video" or "images"
        self.video_path: Path | None = None
        self.cap: cv2.VideoCapture | None = None
        self._cap_pos = -1
        self.fps = 30.0
        self.frame_count = 0
        self.frame_index = 0
        self.width = 0
        self.height = 0

        self.tracks: dict[int, VideoTrack] = {}
        self.images: list[ImageEntry] = []
        self.image_index = 0
        self.image_task_name = "images"
        self.image_source_dir: Path | None = None
        self.classes: list[str] = ["bird"]
        self.selected: int | None = None
        self.out_dir: Path | None = None

        self._frame_bgr: np.ndarray | None = None
        self._loaded_key: tuple[Any, ...] | None = None
        self._photo = None
        self._bg_item: int | None = None
        self._view_scale: float | None = None
        self._view_ox = 0.0
        self._view_oy = 0.0
        self._auto_fit = True

        self._tool = "select"
        self._drag: dict[str, Any] | None = None
        self._pan: dict[str, Any] | None = None
        self._busy = False
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._pending_job: dict[str, Any] | None = None
        self._batch_started: float | None = None
        self._gpu_available = gpu_available()
        self._device_choices = (
            ["GPU", "CPU", "GPU + CPU"] if self._gpu_available else ["CPU"]
        )
        self._settings = load_settings()
        self._keymap = Keymap(self._settings.bindings)
        self._model_presets: dict[str, dict[str, Any]] = {
            str(preset["path"]): preset for preset in load_model_presets()
        }
        self._user_models = [str(path) for path in discover_user_models()]
        if self._settings.mask_model not in SAM_MODELS:
            self._settings.mask_model = "MobileSAM"
        if os.environ.get("OBJ_DETECT_DEVICE", "").strip():
            self._settings.device = (
                "CPU" if inference_device() == "cpu" else "GPU"
            )
        if self._settings.device not in self._device_choices:
            self._settings.device = (
                "GPU"
                if self._gpu_available and inference_device() != "cpu"
                else "CPU"
            )
        self._initial_device = self._settings.device

        self._undo: list[Any] = []
        self._redo: list[Any] = []
        self._dirty = False
        self._settings_dialog: SettingsDialog | None = None
        self._help_dialog: HelpDialog | None = None
        self._full_video_dialog: FullVideoDialog | None = None
        self._tips: TooltipManager | None = None
        self._action_handlers: dict[str, Any] = {}

        self._sidebar_ids: tuple[int, ...] = ()
        self._sidebar_rows: dict[int, ctk.CTkButton] = {}
        self._props_updating = False

        self._resize_after: str | None = None
        self._play_after: str | None = None
        self._play_anchor_time = 0.0
        self._play_anchor_frame = 0.0
        self.playing = False

        self.conf_var = tk.DoubleVar(value=0.10)
        self.replace_var = tk.BooleanVar(value=True)

        self._build()
        self._tips = TooltipManager(self)
        self._attach_tooltips()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._switch_mode_ui(None)
        self._set_tool("select")
        if self._settings.load_error:
            self._set_status(self._settings.load_error)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=10)
        header.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        header.grid_columnconfigure(10, weight=1)

        self.open_btn = ctk.CTkButton(header, text="Открыть файл", width=105, command=self.open_file)
        self.open_btn.grid(row=0, column=0, padx=(10, 4), pady=(10, 4))
        self.folder_btn = ctk.CTkButton(header, text="Открыть папку", width=115, command=self.open_folder)
        self.folder_btn.grid(row=0, column=1, padx=4, pady=(10, 4))
        self.load_labels_btn = ctk.CTkButton(
            header, text="Загрузить разметку", width=140, command=self.open_labels
        )
        self.load_labels_btn.grid(row=0, column=2, padx=4, pady=(10, 4))
        self.save_btn = ctk.CTkButton(
            header, text="Сохранить", width=100, command=lambda: self.save(False)
        )
        self.save_btn.grid(row=0, column=3, padx=4, pady=(10, 4))
        self.save_as_btn = ctk.CTkButton(
            header, text="Сохранить как", width=120, command=lambda: self.save(True)
        )
        self.save_as_btn.grid(row=0, column=4, padx=4, pady=(10, 4))
        self.undo_btn = ctk.CTkButton(
            header, text="↶", width=40, command=self.undo, fg_color=PANEL_2, hover_color="#2c323c"
        )
        self.undo_btn.grid(row=0, column=5, padx=(12, 2), pady=(10, 4))
        self.redo_btn = ctk.CTkButton(
            header, text="↷", width=40, command=self.redo, fg_color=PANEL_2, hover_color="#2c323c"
        )
        self.redo_btn.grid(row=0, column=6, padx=2, pady=(10, 4))
        self.settings_btn = ctk.CTkButton(
            header,
            text="Настройки",
            width=90,
            command=self.open_settings,
            fg_color=PANEL_2,
            hover_color="#2c323c",
        )
        self.settings_btn.grid(row=0, column=7, padx=(12, 2), pady=(10, 4))
        self.help_btn = ctk.CTkButton(
            header,
            text="?",
            width=32,
            command=self.open_help,
            fg_color=PANEL_2,
            hover_color="#2c323c",
        )
        self.help_btn.grid(row=0, column=8, padx=2, pady=(10, 4))
        self.file_label = ctk.CTkLabel(
            header, text="Видео или изображение не выбрано", anchor="w", text_color=MUTED
        )
        self.file_label.grid(row=0, column=10, sticky="ew", padx=(12, 10), pady=(10, 4))

        row2 = ctk.CTkFrame(header, fg_color="transparent")
        row2.grid(row=1, column=0, columnspan=11, sticky="ew", padx=10, pady=(0, 10))
        row2.grid_columnconfigure(1, weight=1)

        def label(text: str) -> ctk.CTkLabel:
            return ctk.CTkLabel(row2, text=text, text_color=MUTED)

        label("Модель YOLO").grid(row=0, column=0, padx=(0, 6))
        self.model_entry = ctk.CTkComboBox(
            row2,
            values=self._model_values(),
            width=260,
            state="normal",
            command=self._on_model_selected,
        )
        self.model_entry.set(DEFAULT_MODEL.name)
        self.model_entry.grid(row=0, column=1, sticky="ew", padx=(0, 12))

        label("conf").grid(row=0, column=2, padx=(0, 6))
        self.conf_slider = ctk.CTkSlider(
            row2,
            from_=0.05,
            to=0.9,
            number_of_steps=17,
            width=140,
            variable=self.conf_var,
            command=self._on_conf,
        )
        self.conf_slider.grid(row=0, column=3, padx=(0, 6))
        self.conf_label = ctk.CTkLabel(row2, text="0.10", width=40)
        self.conf_label.grid(row=0, column=4, padx=(0, 10))

        label("imgsz").grid(row=0, column=5, padx=(0, 6))
        self.imgsz_combo = ctk.CTkComboBox(
            row2, values=["640", "960", "1152", "1280", "1600"], width=86, state="readonly"
        )
        self.imgsz_combo.set("1280")
        self.imgsz_combo.grid(row=0, column=6, padx=(0, 10))

        label("класс").grid(row=0, column=7, padx=(0, 6))
        self.class_combo = ctk.CTkComboBox(
            row2, values=_class_values(self.classes), width=100, state="normal"
        )
        self.class_combo.set("bird")
        self.class_combo.grid(row=0, column=8, padx=(0, 10))

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=1, column=0, sticky="nsew", padx=12, pady=6)
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=1)

        self.left = ctk.CTkScrollableFrame(main, fg_color=PANEL, corner_radius=10, width=225)
        self.left.grid(row=0, column=0, sticky="ns", padx=(0, 8))

        self.video_frame = ctk.CTkFrame(main, fg_color="#000000", corner_radius=10)
        self.video_frame.grid(row=0, column=1, sticky="nsew")
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)

        self.video_canvas = tk.Canvas(
            self.video_frame,
            bg="#000000",
            bd=0,
            highlightthickness=0,
            width=1,
            height=1,
        )
        self.video_canvas.grid(row=0, column=0, sticky="nsew")
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        self.video_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_motion)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.video_canvas.bind("<ButtonPress-3>", self._on_pan_press)
        self.video_canvas.bind("<B3-Motion>", self._on_pan_motion)
        self.video_canvas.bind("<ButtonRelease-3>", self._on_pan_release)
        self.video_canvas.bind("<ButtonPress-2>", self._on_pan_press)
        self.video_canvas.bind("<B2-Motion>", self._on_pan_motion)
        self.video_canvas.bind("<ButtonRelease-2>", self._on_pan_release)
        bind_wheel(self.video_canvas, self._on_canvas_wheel)
        self._show_placeholder("Откройте видео, фото или папку с изображениями")

        self.right = ctk.CTkFrame(main, fg_color=PANEL, corner_radius=10, width=360)
        self.right.grid(row=0, column=2, sticky="ns", padx=(8, 0))
        self.right.grid_propagate(False)
        self.right.grid_rowconfigure(2, weight=1)
        self.right.grid_columnconfigure(0, weight=1)

        self._build_left_panel()
        self._build_right_panel()

        self.timeline = Timeline(
            self, on_seek=self._on_timeline_seek, on_select=self._on_timeline_select
        )
        self.timeline.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 0))
        self.timeline.configure(height=170)
        self.timeline.grid_propagate(False)
        self.timeline.grid_remove()

        self.video_transport = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=10)
        self.video_transport.grid(row=3, column=0, sticky="ew", padx=12, pady=(6, 0))
        self.video_transport.grid_columnconfigure(6, weight=1)
        self.play_btn = ctk.CTkButton(
            self.video_transport, text="▶", width=44, command=self.toggle_play
        )
        self.play_btn.grid(row=0, column=0, padx=(10, 4), pady=8)
        for column, (text, delta) in enumerate(
            [("−10", -10), ("−1", -1), ("+1", 1), ("+10", 10)], start=1
        ):
            ctk.CTkButton(
                self.video_transport,
                text=text,
                width=52,
                command=lambda d=delta: self.step_video(d),
                fg_color=PANEL_2,
                hover_color="#2c323c",
            ).grid(row=0, column=column, padx=3, pady=8)
        self.time_label = ctk.CTkLabel(
            self.video_transport, text="00:00.0 / 00:00.0", font=("DejaVu Sans Mono", 12)
        )
        self.time_label.grid(row=0, column=5, padx=14)
        ctk.CTkLabel(self.video_transport, text="скорость", text_color=MUTED).grid(
            row=0, column=7, padx=(0, 6)
        )
        self.speed_combo = ctk.CTkComboBox(
            self.video_transport,
            values=["0.25×", "0.5×", "1×", "2×", "4×"],
            width=78,
            state="readonly",
            command=self._on_speed,
        )
        self.speed_combo.set("1×")
        self.speed_combo.grid(row=0, column=8, padx=(0, 16))
        self.loop_switch = ctk.CTkSwitch(self.video_transport, text="Повтор")
        self.loop_switch.grid(row=0, column=9, padx=(0, 12), pady=8)
        self.video_transport.grid_remove()

        self.image_transport = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=10)
        self.image_transport.grid(row=3, column=0, sticky="ew", padx=12, pady=(6, 0))
        self.image_transport.grid_columnconfigure(3, weight=1)
        self.image_prev_btn = ctk.CTkButton(
            self.image_transport, text="◀ Фото", width=90, command=lambda: self.step_image(-1)
        )
        self.image_prev_btn.grid(row=0, column=0, padx=(10, 4), pady=8)
        self.image_next_btn = ctk.CTkButton(
            self.image_transport, text="Фото ▶", width=90, command=lambda: self.step_image(1)
        )
        self.image_next_btn.grid(row=0, column=1, padx=4, pady=8)
        self.image_label = ctk.CTkLabel(self.image_transport, text="", anchor="w")
        self.image_label.grid(row=0, column=3, sticky="ew", padx=(14, 10), pady=8)
        self.image_transport.grid_remove()

        status = ctk.CTkFrame(self, fg_color="transparent")
        status.grid(row=4, column=0, sticky="ew", padx=14, pady=(4, 8))
        status.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(
            status, text="Готов · откройте видео, фото или папку", anchor="w", text_color=MUTED
        )
        self.status_label.grid(row=0, column=0, sticky="ew")
        self.progress = ctk.CTkProgressBar(status, width=220, mode="indeterminate")
        self.progress.set(0)
        self.progress.grid(row=0, column=1, padx=10)
        self.progress_text = ctk.CTkLabel(
            status,
            text="",
            width=170,
            anchor="e",
            text_color=MUTED,
        )
        self.progress_text.grid(row=0, column=2, padx=(0, 6))
        self.stop_btn = ctk.CTkButton(
            status,
            text="Остановить",
            width=90,
            command=self._cancel_current_job,
            state="disabled",
            fg_color=PANEL_2,
            hover_color="#2c323c",
        )
        self.stop_btn.grid(row=0, column=3, padx=(6, 0))

    def _build_left_panel(self) -> None:
        ctk.CTkLabel(
            self.left,
            text="Инструмент",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(12, 6))
        self._tool_buttons: dict[str, ctk.CTkButton] = {}
        for tool, text in [
            ("select", "Выбор / правка"),
            ("new", "Новый бокс"),
            ("into_track", "Бокс в трек"),
            ("region_into_track", "Область → в треки"),
            ("region_new_track", "Область → новые треки"),
        ]:
            button = ctk.CTkButton(
                self.left,
                text=text,
                anchor="w",
                height=32,
                command=lambda t=tool: self._set_tool(t),
            )
            button.pack(fill="x", padx=10, pady=2)
            self._tool_buttons[tool] = button

        ctk.CTkLabel(
            self.left,
            text="Нейросеть (YOLO)",
            font=ctk.CTkFont(size=12),
            text_color=MUTED,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 2))
        self.full_frame_btn = ctk.CTkButton(
            self.left,
            text="Весь кадр → NN",
            height=30,
            command=self.run_full_frame,
        )
        self.full_frame_btn.pack(fill="x", padx=10, pady=(8, 2))
        self.full_video_btn = ctk.CTkButton(
            self.left,
            text="Разметить всё видео…",
            height=30,
            fg_color=PANEL_2,
            hover_color="#2c323c",
            command=self.open_full_video_dialog,
        )
        self.full_video_btn.pack(fill="x", padx=10, pady=2)
        self.replace_check = ctk.CTkCheckBox(
            self.left, text="Заменять в области", variable=self.replace_var
        )
        self.replace_check.pack(fill="x", padx=10, pady=(2, 6))

        ctk.CTkLabel(
            self.left,
            text="Маска (SAM)",
            font=ctk.CTkFont(size=12),
            text_color=MUTED,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 2))
        self.video_masks = ctk.CTkSwitch(
            self.left, text="Всё видео", command=self._update_action_states
        )
        self.video_masks.pack(fill="x", padx=10, pady=4)
        self.refine_btn = ctk.CTkButton(
            self.left, text="Уточнить бокс по маске", height=30, command=self.refine_selected
        )
        self.refine_btn.pack(fill="x", padx=10, pady=(8, 2))

        self.fit_btn = ctk.CTkButton(
            self.left,
            text="Вписать кадр",
            height=30,
            fg_color=PANEL_2,
            hover_color="#2c323c",
            command=self.fit_view,
        )
        self.fit_btn.pack(fill="x", padx=10, pady=(8, 8))

        ctk.CTkLabel(
            self.left,
            text="Трек",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(4, 6))
        self.btn_prolong_prev = ctk.CTkButton(
            self.left,
            text="← Продлить",
            height=30,
            fg_color=PANEL_2,
            hover_color="#2c323c",
            command=lambda: self.prolong_track(-1),
        )
        self.btn_prolong_prev.pack(fill="x", padx=10, pady=2)
        self.btn_prolong_next = ctk.CTkButton(
            self.left,
            text="Продлить →",
            height=30,
            fg_color=PANEL_2,
            hover_color="#2c323c",
            command=lambda: self.prolong_track(1),
        )
        self.btn_prolong_next.pack(fill="x", padx=10, pady=2)
        self.btn_fill = ctk.CTkButton(
            self.left,
            text="Заполнить пропуски",
            height=30,
            fg_color=PANEL_2,
            hover_color="#2c323c",
            command=self.fill_selected_track,
        )
        self.btn_fill.pack(fill="x", padx=10, pady=2)
        self.btn_delete_box = ctk.CTkButton(
            self.left,
            text="Удалить бокс",
            height=30,
            fg_color="#4a2a2a",
            hover_color="#5c3333",
            command=self.delete_selected_box,
        )
        self.btn_delete_box.pack(fill="x", padx=10, pady=2)
        self.btn_delete_track = ctk.CTkButton(
            self.left,
            text="Удалить трек",
            height=30,
            fg_color="#4a2a2a",
            hover_color="#5c3333",
            command=self.delete_selected_track,
        )
        self.btn_delete_track.pack(fill="x", padx=10, pady=2)

        self.hotkeys_btn = ctk.CTkButton(
            self.left,
            text="Горячие клавиши…",
            height=28,
            fg_color=PANEL_2,
            hover_color="#2c323c",
            command=lambda: self.open_settings("Клавиши"),
        )
        self.hotkeys_btn.pack(fill="x", padx=10, pady=(14, 10))

    def _build_right_panel(self) -> None:
        props = ctk.CTkFrame(self.right, fg_color="transparent")
        props.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        props.grid_columnconfigure(0, weight=1)
        self.prop_title = ctk.CTkLabel(
            props,
            text="Ничего не выбрано",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        )
        self.prop_title.grid(row=0, column=0, sticky="ew")
        self.prop_info = ctk.CTkLabel(
            props,
            text="",
            text_color=MUTED,
            anchor="w",
            justify="left",
            wraplength=330,
            font=ctk.CTkFont(size=11),
        )
        self.prop_info.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        coord = ctk.CTkFrame(props, fg_color="transparent")
        coord.grid(row=2, column=0, sticky="ew")
        self.prop_entries: dict[str, ctk.CTkEntry] = {}
        for row, (left_key, right_key) in enumerate([("x1", "y1"), ("x2", "y2")]):
            for column_pair, key in ((0, left_key), (2, right_key)):
                ctk.CTkLabel(coord, text=key, text_color=MUTED, width=22).grid(
                    row=row, column=column_pair, padx=(0, 3), pady=2, sticky="w"
                )
                entry = ctk.CTkEntry(coord, width=86)
                entry.grid(row=row, column=column_pair + 1, padx=(0, 10), pady=2, sticky="ew")
                entry.bind("<Return>", lambda _e: self.apply_props())
                self.prop_entries[key] = entry

        ctk.CTkLabel(props, text="класс", text_color=MUTED).grid(
            row=3, column=0, sticky="w", pady=(6, 2)
        )
        self.prop_class_combo = ctk.CTkComboBox(props, values=_class_values(self.classes))
        self.prop_class_combo.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        self.prop_apply_btn = ctk.CTkButton(
            props, text="Применить изменения", height=30, command=self.apply_props
        )
        self.prop_apply_btn.grid(row=5, column=0, sticky="ew")
        self.prop_track_id_frame = ctk.CTkFrame(props, fg_color="transparent")
        self.prop_track_id_frame.grid(row=6, column=0, sticky="ew", pady=(8, 0))
        self.prop_track_id_frame.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            self.prop_track_id_frame, text="Номер трека (ID)", text_color=MUTED
        ).grid(row=0, column=0, sticky="w")
        self.prop_track_id = ctk.CTkEntry(self.prop_track_id_frame, width=96)
        self.prop_track_id.grid(row=0, column=1, sticky="e")
        id_actions = ctk.CTkFrame(self.prop_track_id_frame, fg_color="transparent")
        id_actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        id_actions.grid_columnconfigure((0, 1), weight=1)
        self.prop_id_here_btn = ctk.CTkButton(
            id_actions,
            text="Только этот кадр",
            height=28,
            command=lambda: self.change_track_id("frame"),
        )
        self.prop_id_here_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.prop_id_next_btn = ctk.CTkButton(
            id_actions,
            text="Этот и следующие",
            height=28,
            command=lambda: self.change_track_id("future"),
        )
        self.prop_id_next_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        self.prop_hint = ctk.CTkLabel(
            props,
            text="",
            text_color=MUTED,
            anchor="w",
            justify="left",
            wraplength=330,
            font=ctk.CTkFont(size=10),
        )
        self.prop_hint.grid(row=7, column=0, sticky="ew", pady=(6, 0))

        list_header = ctk.CTkFrame(self.right, fg_color="transparent")
        list_header.grid(row=1, column=0, sticky="ew", padx=10, pady=(8, 4))
        list_header.grid_columnconfigure(0, weight=1)
        self.list_title = ctk.CTkLabel(
            list_header,
            text="На кадре",
            font=ctk.CTkFont(size=13, weight="bold"),
            anchor="w",
        )
        self.list_title.grid(row=0, column=0, sticky="w")
        self.count_label = ctk.CTkLabel(list_header, text="—", text_color=MUTED, anchor="e")
        self.count_label.grid(row=0, column=1, sticky="e")

        self.list_frame = ctk.CTkScrollableFrame(self.right, fg_color="transparent")
        self.list_frame.grid(row=2, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self.empty_label = ctk.CTkLabel(
            self.list_frame, text="Нет объектов", text_color="#6b7385", wraplength=300
        )
        self.empty_label.pack(pady=24)

    def _bind_keys(self) -> None:
        self._action_handlers = {
            "tool.select": lambda: self._key_tool("select"),
            "tool.new": lambda: self._key_tool("new"),
            "tool.into_track": lambda: self._key_tool("into_track"),
            "tool.region_into_track": lambda: self._key_tool("region_into_track"),
            "tool.region_new_track": lambda: self._key_tool("region_new_track"),
            "nn.full_frame": self.run_full_frame,
            "nn.full_video": self.open_full_video_dialog,
            "mask.refine": self.refine_selected,
            "view.fit": self._key_fit,
            "nav.step_prev": lambda: self._key_step(-1, False),
            "nav.step_next": lambda: self._key_step(1, False),
            "nav.step10_prev": lambda: self._key_step(-10, True),
            "nav.step10_next": lambda: self._key_step(10, True),
            "nav.first": lambda: self._key_home_end(True),
            "nav.last": lambda: self._key_home_end(False),
            "transport.play_pause": self._key_space,
            "box.delete": self._key_delete,
            "track.delete": self.delete_selected_track,
            "track.prolong_prev": lambda: self.prolong_track(-1),
            "track.prolong_next": lambda: self.prolong_track(1),
            "track.fill_gaps": self.fill_selected_track,
            "track.id_edit": self._focus_track_id,
            "selection.clear": self._key_escape,
            "app.undo": lambda: self._key_undo(False),
            "app.redo": lambda: self._key_undo(True),
            "app.save": lambda: self._key_save(False),
            "app.save_as": lambda: self._key_save(True),
            "app.open_file": self.open_file,
            "app.open_folder": self.open_folder,
            "app.load_labels": self.open_labels,
            "app.settings": self.open_settings,
            "app.help": self.open_help,
        }
        self.bind("<KeyPress>", self._on_keypress, add="+")

    def _on_keypress(self, event: tk.Event) -> str | None:
        if self._is_typing():
            return None
        if self._settings_dialog is not None and self._settings_dialog.winfo_exists():
            return None
        if self._help_dialog is not None and self._help_dialog.winfo_exists():
            return None
        if self._full_video_dialog is not None and self._full_video_dialog.winfo_exists():
            return None
        action_id = self._keymap.action_for_event(event)
        if action_id is None:
            return None
        handler = self._action_handlers.get(action_id)
        if handler is None:
            return None
        if self._tips is not None:
            self._tips.hide()
        handler()
        return "break"

    def _focus_track_id(self) -> None:
        if self.mode != "video" or self.selected is None or self._busy:
            return
        try:
            self.prop_track_id.focus_set()
            self.prop_track_id.select_range(0, "end")
            self.prop_track_id.icursor("end")
        except tk.TclError:
            pass

    def open_settings(self, tab: str | None = None) -> None:
        if self._busy:
            return
        if self._settings_dialog is not None and self._settings_dialog.winfo_exists():
            self._settings_dialog.lift()
            self._settings_dialog.focus_force()
            return
        if self._tips is not None:
            self._tips.hide()
        if tab is None:
            tab = "Маска"
        hardware = (
            "Доступно: GPU (cuda) + CPU"
            if self._gpu_available and gpu_device() == "cuda"
            else "Доступно: GPU (MPS) + CPU"
            if self._gpu_available
            else "GPU не найден, доступен только CPU"
        )
        if os.environ.get("OBJ_DETECT_DEVICE", "").strip():
            hardware += f"\nСтартовое устройство задано OBJ_DETECT_DEVICE={os.environ['OBJ_DETECT_DEVICE']}"
        dialog = SettingsDialog(
            self,
            settings=self._settings,
            keymap=self._keymap,
            mask_models=list(SAM_MODELS),
            device_choices=self._device_choices,
            hardware_text=hardware,
            on_save=self._apply_settings,
            initial_tab=tab,
        )
        self._settings_dialog = dialog
        dialog.bind(
            "<Destroy>",
            lambda event, d=dialog: self._settings_dialog_destroyed(event, d),
            add="+",
        )

    def _settings_dialog_destroyed(self, event: tk.Event, dialog: SettingsDialog) -> None:
        if event.widget is dialog and self._settings_dialog is dialog:
            self._settings_dialog = None

    def _apply_settings(self, settings: Settings) -> None:
        if settings.mask_model not in SAM_MODELS:
            raise ValueError("Неизвестная модель маски")
        if settings.device not in self._device_choices:
            raise ValueError("Выбранное устройство недоступно")
        save_settings(settings)
        self._settings = settings
        self._keymap = Keymap(self._settings.bindings)
        self._update_action_states()
        self._set_status(
            f"Настройки сохранены: маска {self._settings.mask_model} · "
            f"вычисления {self._settings.device}"
        )

    def open_help(self) -> None:
        if self._help_dialog is not None and self._help_dialog.winfo_exists():
            self._help_dialog.lift()
            return
        if self._tips is not None:
            self._tips.hide()
        dialog = HelpDialog(self, self._keymap)
        self._help_dialog = dialog
        dialog.bind(
            "<Destroy>",
            lambda event, d=dialog: self._help_dialog_destroyed(event, d),
            add="+",
        )

    def _help_dialog_destroyed(self, event: tk.Event, dialog: HelpDialog) -> None:
        if event.widget is dialog and self._help_dialog is dialog:
            self._help_dialog = None

    def _full_video_default_out_dir(self, model_text: str, stride: int) -> Path:
        if self.video_path is None:
            return ROOT / "autolabel"
        video = self.video_path.expanduser().resolve()
        model_slug = _clean_name(Path(model_text).stem, "model")
        base = video.parent / (
            f"{video.stem}_autolabel_{model_slug}_stride{stride}"
        )
        candidate = base
        index = 2
        while candidate.exists():
            candidate = base.with_name(f"{base.name}_{index}")
            index += 1
        return candidate

    def open_full_video_dialog(self) -> None:
        if self._busy or self.mode != "video" or self.video_path is None:
            return
        if self._full_video_dialog is not None and self._full_video_dialog.winfo_exists():
            self._full_video_dialog.lift()
            return
        if self._tips is not None:
            self._tips.hide()
        model = self.model_entry.get().strip() or DEFAULT_MODEL.name
        classes = self.class_combo.get().strip() or (
            self.classes[0] if self.classes else "bird"
        )
        imgsz = self.imgsz_combo.get().strip() or "1280"
        device = self._single_device()
        device_text = "CPU" if device == "cpu" else f"GPU ({device})"
        dialog = FullVideoDialog(
            self,
            video_path=self.video_path.expanduser().resolve(),
            frame_count=self.frame_count,
            model=model,
            classes=classes,
            conf=float(self.conf_var.get()),
            imgsz=imgsz,
            device_text=device_text,
            default_out=self._full_video_default_out_dir(model, 2),
            model_choices=self._model_values(),
            imgsz_choices=["640", "960", "1152", "1280", "1600"],
            model_presets=self._model_presets,
            current_out_dir=self.out_dir,
            on_start=self._start_full_video_job,
        )
        self._full_video_dialog = dialog
        dialog.bind(
            "<Destroy>",
            lambda event, d=dialog: self._full_video_dialog_destroyed(event, d),
            add="+",
        )

    def _full_video_dialog_destroyed(
        self, event: tk.Event, dialog: FullVideoDialog
    ) -> None:
        if event.widget is dialog and self._full_video_dialog is dialog:
            self._full_video_dialog = None

    def _start_full_video_job(self, options: dict[str, object]) -> None:
        if self._busy or self.mode != "video" or self.video_path is None:
            return
        self.pause()
        model = str(options["model"]).strip()
        classes = str(options["classes"]).strip()
        out_dir = Path(options["out_dir"]).expanduser().resolve()
        job: dict[str, Any] = {
            "kind": "autolabel_video",
            "video": self.video_path.expanduser().resolve(),
            "out_dir": out_dir,
            "model": model,
            "classes": classes,
            "conf": float(options["conf"]),
            "imgsz": int(options["imgsz"]),
            "stride": int(options["stride"]),
            "batch_size": int(options["batch_size"]),
            "background_filter": bool(options["background_filter"]),
            "overwrite": bool(options["overwrite"]),
            "load_result": bool(options["load_result"]),
            "frame_count": self.frame_count,
            "device": self._single_device(),
            "cancel": threading.Event(),
        }
        release_model_caches()
        self._start_worker(
            job,
            f"Авторазметка всего видео: {Path(model).name} · {classes}…",
        )

    def _action_tip(
        self,
        action_id: str,
        extra: str | Callable[[], str] | None = None,
    ) -> Callable[[], str]:
        def provider() -> str:
            spec = ACTION_BY_ID.get(action_id)
            lines: list[str] = []
            if spec is not None:
                lines.append(spec.title)
                if spec.description:
                    lines.append(spec.description)
            key = self._keymap.display(action_id)
            lines.append(
                f"Клавиша: {key}" if key != "не назначено" else "Клавиша не назначена"
            )
            if extra is not None:
                lines.append(extra() if callable(extra) else extra)
            return "\n".join(lines)

        return provider

    def _replace_tip(self) -> str:
        state = "включено" if self.replace_var.get() else "выключено"
        return (
            "Заменять старые рамки в распознанной области.\n"
            "Если выключено, старые рамки остаются, а новые добавляются только "
            "там, где они не перекрывают существующие.\n"
            f"Сейчас: {state}."
        )

    def _refine_tip(self) -> str:
        batch = self.mode == "video" and bool(self.video_masks.get())
        job = self._pending_job or {}
        if self._busy and job.get("kind") == "autolabel_video":
            what = "Сейчас идёт авторазметка всего видео; уточнение по маске недоступно."
        elif self._busy and job and "cancel" in job:
            what = "Остановить пакетное уточнение масок."
        elif batch:
            what = "Пакетно уточнить маски всех рамок видео; повторное нажатие остановит обработку."
        else:
            what = "Уточнить границы выбранного бокса по маске."
        return (
            f"Уточнить по маске\n{what}\n"
            f"Модель: {self._settings.mask_model}\n"
            f"Клавиша: {self._keymap.display('mask.refine')}"
        )

    def _attach_tooltips(self) -> None:
        if self._tips is None:
            return
        tips = self._tips
        for action_id, widget in [
            ("app.open_file", self.open_btn),
            ("app.open_folder", self.folder_btn),
            ("app.load_labels", self.load_labels_btn),
            ("app.save", self.save_btn),
            ("app.save_as", self.save_as_btn),
            ("app.undo", self.undo_btn),
            ("app.redo", self.redo_btn),
            ("app.settings", self.settings_btn),
            ("app.help", self.help_btn),
            ("nn.full_frame", self.full_frame_btn),
            ("nn.full_video", self.full_video_btn),
            ("view.fit", self.fit_btn),
            ("box.delete", self.btn_delete_box),
            ("track.delete", self.btn_delete_track),
            ("track.prolong_prev", self.btn_prolong_prev),
            ("track.prolong_next", self.btn_prolong_next),
            ("track.fill_gaps", self.btn_fill),
            ("transport.play_pause", self.play_btn),
            ("nav.step_prev", self.image_prev_btn),
            ("nav.step_next", self.image_next_btn),
        ]:
            tips.attach(widget, self._action_tip(action_id))
        for tool, button in self._tool_buttons.items():
            tips.attach(button, self._action_tip(f"tool.{tool}"))
        tips.attach(self.replace_check, self._replace_tip)
        tips.attach(
            self.video_masks,
            "Пакетно обработать маски всех рамок видео.\n"
            "Модель и устройство выбираются в настройках.",
        )
        tips.attach(
            self.conf_slider,
            "Порог уверенности детектора (conf).\n"
            "Ниже — больше находок и ложных срабатываний.",
        )
        tips.attach(
            self.model_entry,
            "Модель YOLO для распознавания объектов.\n"
            "Свои модели можно положить в ~/.config/label-editor/models/.",
        )
        tips.attach(
            self.imgsz_combo,
            "Разрешение обработки (imgsz).\n"
            "Больше — точнее для мелких объектов, но медленнее.",
        )
        tips.attach(
            self.class_combo,
            "Класс, который получат новые боксы.\n"
            "Класс также можно изменить в свойствах выбранного объекта.",
        )
        tips.attach(self.refine_btn, self._refine_tip)
        tips.attach(self.speed_combo, "Скорость воспроизведения видео.")
        tips.attach(self.loop_switch, "Повторять видео после окончания.")
        tips.attach(
            self.prop_apply_btn,
            "Применить изменения свойств.\n"
            "Координаты меняют только текущий кадр, класс — весь трек.",
        )
        tips.attach(
            self.prop_class_combo,
            "Класс выбранного объекта.\n"
            "После изменения нажмите «Применить изменения»: класс меняется у всего трека.",
        )
        tips.attach(
            self.prop_id_here_btn,
            "Перенести этот бокс в новый ID только на текущем кадре.",
        )
        tips.attach(
            self.prop_id_next_btn,
            "Перенести этот бокс и все последующие кадры трека в новый ID.",
        )
        tips.attach(
            self.hotkeys_btn,
            "Открыть редактор горячих клавиш.",
        )
        tips.attach(
            self.stop_btn,
            "Остановить текущую обработку: маски или авторазметку всего видео.",
        )

    # ------------------------------------------------------------------
    # geometry / helpers
    # ------------------------------------------------------------------

    def _entry_index(self) -> ImageEntry | None:
        if self.mode != "images" or not self.images:
            return None
        if 0 <= self.image_index < len(self.images):
            return self.images[self.image_index]
        return None

    def _current_items(self) -> list[tuple[int, Box, str, float]]:
        items: list[tuple[int, Box, str, float]] = []
        if self.mode == "video":
            for track_id, track in self.tracks.items():
                ann = track.boxes.get(self.frame_index)
                if ann is not None:
                    items.append((track_id, ann.box, track.label or "bird", ann.score))
        elif self.mode == "images":
            entry = self._entry_index()
            if entry is not None:
                for uid, ann in entry.boxes.items():
                    items.append((uid, ann.box, ann.label or "bird", ann.score))
        items.sort(key=lambda item: item[0])
        return items

    def _current_has_media(self) -> bool:
        return self.mode is not None and (
            (self.mode == "video" and self.video_path is not None)
            or (self.mode == "images" and bool(self.images))
        )

    def _selected_box(self) -> tuple[AnnBox | None, str | None]:
        if self.selected is None:
            return None, None
        if self.mode == "video":
            track = self.tracks.get(self.selected)
            if track is None:
                return None, None
            return track.boxes.get(self.frame_index), track.label
        if self.mode == "images":
            entry = self._entry_index()
            if entry is None:
                return None, None
            ann = entry.boxes.get(self.selected)
            if ann is None:
                return None, None
            return ann, ann.label
        return None, None

    def _screen_box(self, box: Box) -> tuple[float, float, float, float]:
        scale = self._view_scale or 1.0
        return (
            box.x1 * scale + self._view_ox,
            box.y1 * scale + self._view_oy,
            box.x2 * scale + self._view_ox,
            box.y2 * scale + self._view_oy,
        )

    def _screen_to_image(self, x: float, y: float) -> tuple[float, float]:
        scale = self._view_scale or 1.0
        return (x - self._view_ox) / scale, (y - self._view_oy) / scale

    def _show_placeholder(self, text: str) -> None:
        canvas = self.video_canvas
        canvas.delete("all")
        self._photo = None
        self._bg_item = None
        canvas.create_text(
            max(1, canvas.winfo_width()) // 2,
            max(1, canvas.winfo_height()) // 2,
            text=text,
            fill="#5c6472",
            font=("DejaVu Sans", 15),
            tags=("placeholder",),
        )

    def _ensure_frame(self) -> None:
        if not self._current_has_media():
            return
        if self.mode == "video":
            key = ("video", self.frame_index)
            if self._loaded_key == key and self._frame_bgr is not None:
                return
            frame = self._read_video_frame(self.frame_index)
            if frame is None:
                return
            self._frame_bgr = frame
            self._loaded_key = key
            self.height, self.width = frame.shape[:2]
            return
        entry = self._entry_index()
        if entry is None:
            return
        key = ("image", self.image_index, entry.path)
        if self._loaded_key == key and self._frame_bgr is not None:
            return
        frame = cv2.imread(str(entry.path))
        if frame is None:
            messagebox.showerror("Ошибка", f"Не удалось открыть изображение:\n{entry.path}")
            return
        self._frame_bgr = frame
        self._loaded_key = key
        self.height, self.width = frame.shape[:2]

    def _fit_view(self) -> None:
        if self.width <= 0 or self.height <= 0:
            return
        canvas_w = max(1, self.video_canvas.winfo_width())
        canvas_h = max(1, self.video_canvas.winfo_height())
        scale = min((canvas_w - 8) / self.width, (canvas_h - 8) / self.height)
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        self._view_scale = scale
        self._view_ox = (canvas_w - self.width * scale) / 2.0
        self._view_oy = (canvas_h - self.height * scale) / 2.0
        self._auto_fit = True

    def fit_view(self) -> None:
        if not self._current_has_media():
            return
        self._fit_view()
        self._render(sync_ui=False)

    def _on_canvas_resize(self, _event=None) -> None:
        if not self._current_has_media():
            return
        if self._resize_after is not None:
            try:
                self.after_cancel(self._resize_after)
            except tk.TclError:
                pass
        self._resize_after = self.after(80, self._after_resize)

    def _after_resize(self) -> None:
        self._resize_after = None
        if not self._current_has_media():
            return
        if self._auto_fit:
            self._fit_view()
        self._render(sync_ui=False)

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------

    def _render(self, sync_ui: bool = True) -> None:
        if not self._current_has_media():
            return
        self._ensure_frame()
        if self._frame_bgr is None:
            return
        canvas = self.video_canvas
        canvas_w = max(1, canvas.winfo_width())
        canvas_h = max(1, canvas.winfo_height())
        if canvas_w <= 1 or canvas_h <= 1:
            return
        if self._auto_fit or self._view_scale is None:
            self._fit_view()
            if self._view_scale is None:
                return

        warp = np.array(
            [[self._view_scale, 0.0, self._view_ox], [0.0, self._view_scale, self._view_oy]],
            dtype=np.float32,
        )
        display = cv2.warpAffine(
            self._frame_bgr,
            warp,
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))

        if not canvas.find_withtag("bg"):
            canvas.delete("placeholder")
            self._bg_item = canvas.create_image(0, 0, anchor="nw", image=self._photo, tags=("bg",))
        else:
            canvas.itemconfigure("bg", image=self._photo)
        canvas.tag_lower("bg")
        self._redraw_overlays()

        if sync_ui and not self.playing:
            self._sync_current_list()
            self._refresh_props()
            self._update_action_states()

        self._update_time_label()
        if self.mode == "video":
            seconds = self.frame_index / self.fps if self.fps else 0.0
            self.timeline.set_playhead(seconds)
        self._update_image_label()

    def _redraw_overlays(self) -> None:
        canvas = self.video_canvas
        canvas.delete("overlay")
        if not self._current_has_media():
            return
        frames_items = self._current_items()
        items = list(frames_items)
        items.sort(key=lambda item: (item[0] == self.selected, item[0]))
        selected_present = False
        for uid, box, _label, _score in items:
            is_selected = uid == self.selected
            if is_selected:
                selected_present = True
                color = SELECTED
            else:
                color = color_for(uid)
            x1, y1, x2, y2 = self._screen_box(box)
            canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                outline=color,
                width=3 if is_selected else 2,
                tags=("overlay", "box"),
            )
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                label = f"{_label} #{uid}" if _label else f"#{uid}"
                anchor = "sw"
                ty = y1 - 2
                if ty < 14:
                    anchor = "nw"
                    ty = y1 + 2
                text_id = canvas.create_text(
                    x1 + 2,
                    ty,
                    text=label,
                    anchor=anchor,
                    fill="#0b0d10",
                    font=("DejaVu Sans", 9, "bold"),
                    tags=("overlay", "label"),
                )
                bbox = canvas.bbox(text_id)
                if bbox:
                    bg = canvas.create_rectangle(
                        bbox[0] - 3,
                        bbox[1] - 2,
                        bbox[2] + 3,
                        bbox[3] + 2,
                        fill=color,
                        outline="",
                        tags=("overlay", "label-bg"),
                    )
                    canvas.tag_lower(bg, text_id)

        if selected_present:
            self._draw_handles()

        if self._drag is not None and self._drag.get("kind") in ("create", "region"):
            box = self._drag.get("current")
            if box is not None:
                x1, y1, x2, y2 = self._screen_box(box)
                canvas.create_rectangle(
                    x1,
                    y1,
                    x2,
                    y2,
                    outline="#22d3ee",
                    width=2,
                    dash=(5, 3),
                    tags=("overlay", "preview"),
                )

        self._draw_hud()

    def _draw_handles(self) -> None:
        ann, _label = self._selected_box()
        if ann is None:
            return
        x1, y1, x2, y2 = self._screen_box(ann.box)
        if x2 - x1 < 14 or y2 - y1 < 14:
            return
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        handles = {
            "nw": (x1, y1),
            "n": (cx, y1),
            "ne": (x2, y1),
            "e": (x2, cy),
            "se": (x2, y2),
            "s": (cx, y2),
            "sw": (x1, y2),
            "w": (x1, cy),
        }
        for hx, hy in handles.values():
            self.video_canvas.create_rectangle(
                hx - 3,
                hy - 3,
                hx + 3,
                hy + 3,
                fill="#ffffff",
                outline="#000000",
                width=1,
                tags=("overlay", "handle"),
            )

    def _draw_hud(self) -> None:
        canvas = self.video_canvas
        if self.mode == "video":
            seconds = self.frame_index / self.fps if self.fps else 0.0
            text = (
                f"кадр {self.frame_index + 1}/{self.frame_count}  ·  {fmt_time(seconds)}  ·  "
                f"масштаб {(self._view_scale or 0) * 100:.0f}%"
            )
        else:
            entry = self._entry_index()
            name = entry.cvat_name if entry is not None else ""
            text = (
                f"фото {self.image_index + 1}/{len(self.images)}  ·  {name}  ·  "
                f"масштаб {(self._view_scale or 0) * 100:.0f}%"
            )
        if self._busy:
            text += "  ·  NN…"
        text_id = canvas.create_text(
            10,
            8,
            text=text,
            anchor="nw",
            fill="#e7ebf3",
            font=("DejaVu Sans", 10),
            tags=("overlay", "hud"),
        )
        bbox = canvas.bbox(text_id)
        if bbox:
            bg = canvas.create_rectangle(
                bbox[0] - 4,
                bbox[1] - 2,
                bbox[2] + 4,
                bbox[3] + 2,
                fill="#0c0f14",
                outline="",
                tags=("overlay", "hud-bg"),
            )
            canvas.tag_lower(bg, text_id)

    # ------------------------------------------------------------------
    # media loading
    # ------------------------------------------------------------------

    def open_file(self) -> None:
        if self._busy:
            return
        path = filedialog.askopenfilename(title="Открыть видео или фото", filetypes=MEDIA_TYPES)
        if not path:
            return
        self.load_path(Path(path))

    def open_folder(self) -> None:
        if self._busy:
            return
        path = filedialog.askdirectory(title="Открыть папку с изображениями")
        if not path:
            return
        self.load_path(Path(path))

    def load_path(self, path: Path, labels_path: Path | None = None, frame: int = 0) -> None:
        if self._busy:
            return
        if not path.exists():
            messagebox.showerror("Ошибка", f"Путь не найден:\n{path}")
            return
        if not self._confirm_discard():
            return
        if path.is_dir():
            self._load_image_folder(path, labels_path, frame)
        elif path.suffix.lower() in VIDEO_EXTS:
            self._load_video(path, labels_path, frame)
        elif path.suffix.lower() in IMAGE_EXTS:
            self._load_images([path], path.stem, labels_path, None, frame)
        else:
            messagebox.showerror("Ошибка", f"Неподдерживаемый файл:\n{path}")

    def _reset_session(self) -> None:
        self.pause()
        self._release_cap()
        self.mode = None
        self.video_path = None
        self.image_source_dir = None
        self.fps = 30.0
        self.frame_count = 0
        self.frame_index = 0
        self.width = 0
        self.height = 0
        self.tracks = {}
        self.images = []
        self.image_index = 0
        self.classes = ["bird"]
        self.selected = None
        self.out_dir = None
        self._frame_bgr = None
        self._loaded_key = None
        self._view_scale = None
        self._auto_fit = True
        self._undo.clear()
        self._redo.clear()
        self._dirty = False
        self._drag = None
        self._pan = None
        self._sidebar_ids = ()
        self._update_title()
        self._switch_mode_ui(None)
        self._set_tool("select")
        self.file_label.configure(text="Видео или изображение не выбрано")
        self._show_placeholder("Откройте видео, фото или папку с изображениями")

    def _load_video(self, video_path: Path, labels_path: Path | None, frame: int) -> None:
        self._reset_session()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            messagebox.showerror("Ошибка", f"Не удалось открыть видео:\n{video_path}")
            return
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_count <= 0:
            count = 0
            while True:
                ok, _frame = cap.read()
                if not ok:
                    break
                count += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = count
        if frame_count <= 0:
            cap.release()
            messagebox.showerror("Ошибка", f"В видео нет кадров:\n{video_path}")
            return
        self.cap = cap
        self._cap_pos = -1
        self.video_path = video_path
        self.mode = "video"
        self.fps = fps
        self.frame_count = frame_count
        self.frame_index = max(0, min(frame_count - 1, frame))
        self.width = width
        self.height = height
        self.image_task_name = "images"
        self.image_source_dir = None
        self._switch_mode_ui("video")
        self._set_class_values(select_default=True)
        self.file_label.configure(text=str(video_path))
        self._update_title()
        self._load_labels_auto_or_explicit(labels_path)
        self._auto_fit = True
        self._render()
        self._refresh_timeline(reset=True)
        self._update_image_label()
        counts = len(self.tracks)
        self._set_status(
            f"Видео: {frame_count} кадров, {fps:.2f} fps · треков: {counts}"
        )
        self.video_canvas.focus_set()

    def _load_image_folder(self, folder: Path, labels_path: Path | None, frame: int) -> None:
        files = _image_files(folder)
        if not files:
            messagebox.showinfo("Нет изображений", f"В папке нет поддерживаемых изображений:\n{folder}")
            return
        self._load_images(files, folder.name or "images", labels_path, folder, frame)

    def _load_images(
        self,
        paths: Sequence[Path],
        task_name: str,
        labels_path: Path | None,
        source_dir: Path | None,
        frame: int,
    ) -> None:
        self._reset_session()
        used: set[str] = set()
        entries: list[ImageEntry] = []
        for path in paths:
            try:
                width, height = _read_image_size(path)
            except Exception:
                continue
            stem = _safe_stem(path.stem)
            candidate = stem
            suffix = 2
            while candidate in used:
                candidate = f"{stem}_{suffix}"
                suffix += 1
            used.add(candidate)
            entries.append(
                ImageEntry(
                    path=path,
                    out_stem=candidate,
                    cvat_name=f"{candidate}{path.suffix}",
                    width=width,
                    height=height,
                )
            )
        if not entries:
            messagebox.showerror("Ошибка", "Не удалось прочитать изображения")
            return
        self.mode = "images"
        self.images = entries
        self.image_index = max(0, min(len(entries) - 1, frame))
        self.image_task_name = task_name
        self.image_source_dir = source_dir
        self.width = entries[self.image_index].width
        self.height = entries[self.image_index].height
        self.fps = 1.0
        self.frame_count = len(entries)
        self.frame_index = 0
        self._switch_mode_ui("images")
        self._set_class_values(select_default=True)
        self.file_label.configure(text=str(source_dir or entries[0].path))
        self._update_title()
        self._load_labels_auto_or_explicit(labels_path)
        self._auto_fit = True
        self._render()
        self._update_image_label()
        self._set_status(f"Изображений: {len(entries)}")
        self.video_canvas.focus_set()

    def _release_cap(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _read_video_frame(self, index: int) -> np.ndarray | None:
        if self.cap is None:
            return None
        index = max(0, index)
        if self.frame_count > 0:
            index = min(index, self.frame_count - 1)
        if self._cap_pos != index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._cap_pos = index
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._cap_pos = index + 1
        return frame

    def _load_labels_auto_or_explicit(self, labels_path: Path | None) -> None:
        if labels_path is None:
            if self.mode == "video" and self.video_path is not None:
                labels_path = _find_video_labels(self.video_path)
            elif self.mode == "images":
                if self.image_source_dir is not None:
                    labels_path = _find_folder_labels(self.image_source_dir)
                elif self.images:
                    labels_path = _find_image_labels(self.images[0].path)
        if labels_path is None:
            return
        try:
            self._load_labels_from_path(labels_path, announce=False)
        except Exception as exc:
            messagebox.showerror("Ошибка разметки", str(exc))

    def _load_labels_from_path(self, path: Path, announce: bool = True) -> None:
        if self.mode is None:
            messagebox.showinfo("Нет материала", "Сначала откройте видео или изображение.")
            return
        if announce and self._has_annotations():
            if not messagebox.askyesno(
                "Заменить разметку?",
                "Текущая разметка будет заменена загруженной. Продолжить?",
            ):
                return
        if self.mode == "video":
            tracks, classes = load_video_annotations(path, self.frame_count)
            self.tracks = tracks
            self.selected = None
        else:
            records, classes = load_image_records(path)
            backup = copy.deepcopy(self.images)
            for entry in self.images:
                entry.boxes.clear()
            matched = apply_image_records(self.images, records)
            if matched == 0:
                self.images = backup
                raise ValueError("в файле не найдено изображений из текущей папки")
            self.selected = None
        self.classes = classes or ["bird"]
        ensure_classes(
            self.classes,
            (track.label for track in self.tracks.values())
            if self.mode == "video"
            else (
                ann.label
                for entry in self.images
                for ann in entry.boxes.values()
            ),
        )
        self._set_class_values(select_default=True)
        self.out_dir = _labels_root(path)
        self._undo.clear()
        self._redo.clear()
        self._dirty = False
        self._auto_fit = True
        self._update_title()
        self._refresh_timeline(reset=True)
        self._render()
        if announce:
            self._set_status(f"Разметка загружена: {path}")
        else:
            self._set_status(f"Разметка: {path}")

    def _confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        return messagebox.askyesno(
            "Несохранённые изменения",
            "Есть несохранённые изменения. Продолжить без сохранения?",
        )

    def _has_annotations(self) -> bool:
        if self.mode == "video":
            return any(track.boxes for track in self.tracks.values())
        if self.mode == "images":
            return any(entry.boxes for entry in self.images)
        return False

    def open_labels(self) -> None:
        if self._busy or self.mode is None:
            if self.mode is None:
                messagebox.showinfo("Нет материала", "Сначала откройте видео или изображение.")
            return
        path = filedialog.askopenfilename(title="Загрузить разметку", filetypes=LABEL_TYPES)
        if not path:
            return
        try:
            self._load_labels_from_path(Path(path), announce=True)
        except Exception as exc:
            messagebox.showerror("Ошибка разметки", str(exc))

    # ------------------------------------------------------------------
    # mode / classes / action state
    # ------------------------------------------------------------------

    def _switch_mode_ui(self, mode: str | None) -> None:
        if hasattr(self, "list_title"):
            self.list_title.configure(text="На изображении" if mode == "images" else "На кадре")
        if hasattr(self, "prop_track_id_frame"):
            if mode == "video":
                self.prop_track_id_frame.grid()
            else:
                self.prop_track_id_frame.grid_remove()
        if mode == "video":
            self.timeline.grid()
            self.video_transport.grid()
            self.image_transport.grid_remove()
        elif mode == "images":
            self.timeline.grid_remove()
            self.video_transport.grid_remove()
            self.image_transport.grid()
        else:
            self.timeline.grid_remove()
            self.video_transport.grid_remove()
            self.image_transport.grid_remove()
        self._update_action_states()

    def _set_class_values(self, select_default: bool = False) -> None:
        values = _class_values(self.classes)
        self.class_combo.configure(values=values)
        self.prop_class_combo.configure(values=values)
        if select_default:
            current = self.class_combo.get().strip()
            if current not in values:
                self.class_combo.set(values[0])
        elif not self.class_combo.get().strip():
            self.class_combo.set(values[0])

    def _update_action_states(self) -> None:
        has_media = self._current_has_media()
        has_video = self.mode == "video" and has_media
        has_images = self.mode == "images" and has_media
        has_track = has_video and self.selected is not None and self.selected in self.tracks
        has_box = self._selected_box()[0] is not None
        batch = self.mode == "video" and bool(self.video_masks.get())
        job = self._pending_job or {}
        mask_running = (
            self._busy
            and "cancel" in job
            and job.get("kind") != "autolabel_video"
        )
        self.video_masks.configure(state="normal" if self.mode == "video" and not self._busy else "disabled")
        self.refine_btn.configure(
            text="Остановить" if mask_running else "Уточнить всё видео" if batch else "Уточнить бокс по маске",
            state="normal" if mask_running or (not self._busy and (bool(self.tracks) if batch else has_box)) else "disabled",
        )
        self.replace_check.configure(
            state="normal" if has_media and not self._busy else "disabled"
        )
        self.settings_btn.configure(state="disabled" if self._busy else "normal")
        self.hotkeys_btn.configure(state="disabled" if self._busy else "normal")
        for tool, button in self._tool_buttons.items():
            enabled = has_media and not (tool == "into_track" and not has_video)
            button.configure(state="normal" if enabled and not self._busy else "disabled")
        self.btn_prolong_prev.configure(
            state="normal"
            if has_track and has_box and self.frame_index > 0 and not self._busy
            else "disabled"
        )
        self.btn_prolong_next.configure(
            state="normal"
            if has_track
            and has_box
            and self.frame_index + 1 < self.frame_count
            and not self._busy
            else "disabled"
        )
        self.btn_fill.configure(
            state="normal" if has_track and not self._busy else "disabled"
        )
        self.btn_delete_box.configure(
            state="normal" if has_box and not self._busy else "disabled"
        )
        self.btn_delete_track.configure(
            state="normal" if has_track and not self._busy else "disabled"
        )
        self.undo_btn.configure(
            state="normal" if self._undo and not self._busy else "disabled"
        )
        self.redo_btn.configure(
            state="normal" if self._redo and not self._busy else "disabled"
        )
        self.save_btn.configure(state="normal" if has_media and not self._busy else "disabled")
        self.save_as_btn.configure(
            state="normal" if has_media and not self._busy else "disabled"
        )
        self.full_frame_btn.configure(
            state="normal" if has_media and not self._busy else "disabled"
        )
        self.full_video_btn.configure(
            state="normal" if has_video and not self._busy else "disabled"
        )
        self.stop_btn.configure(
            state="normal"
            if self._busy and "cancel" in job
            else "disabled"
        )
        self.open_btn.configure(state="normal" if not self._busy else "disabled")
        self.folder_btn.configure(state="normal" if not self._busy else "disabled")
        self.load_labels_btn.configure(
            state="normal" if has_media and not self._busy else "disabled"
        )
        if not has_media:
            self._clear_sidebar()
            self._refresh_props()

    # ------------------------------------------------------------------
    # timeline / sidebar
    # ------------------------------------------------------------------

    def _timeline_data(self) -> SimpleNamespace:
        timeline_tracks: dict[int, Track] = {}
        for track_id, track in self.tracks.items():
            frames = sorted(frame for frame in track.boxes if 0 <= frame < self.frame_count)
            if not frames:
                continue
            timeline_tracks[track_id] = Track(
                track_id=track_id,
                name=track.label or "bird",
                frames=frames,
                best_score=max((track.boxes[frame].score for frame in frames), default=1.0),
                spans=_build_spans(frames, self.fps),
            )
        duration = self.frame_count / self.fps if self.fps > 0 else 0.0
        return SimpleNamespace(duration=duration, tracks=timeline_tracks, fps=self.fps)

    def _refresh_timeline(self, reset: bool = False) -> None:
        if self.mode != "video" or not self._current_has_media():
            return
        self.timeline.set_analysis(self._timeline_data(), preserve_view=not reset)
        seconds = self.frame_index / self.fps if self.fps else 0.0
        self.timeline.set_playhead(seconds)
        self.timeline.set_selected(self.selected)
        self.timeline.redraw()

    def _on_timeline_seek(self, seconds: float) -> None:
        if self._busy or self.mode != "video":
            return
        new_frame = max(
            0, min(self.frame_count - 1, int(round(seconds * self.fps)))
        )
        if new_frame == self.frame_index:
            return
        self.pause()
        self.frame_index = new_frame
        self._render()

    def _on_timeline_select(self, track_id: int | None) -> None:
        if self._busy or self.mode != "video":
            return
        self.select_object(track_id)

    def _clear_sidebar(self) -> None:
        for button in self._sidebar_rows.values():
            button.destroy()
        self._sidebar_rows.clear()
        self._sidebar_ids = ()
        self.empty_label.configure(text="Нет объектов")
        self.empty_label.pack(pady=24)
        self.count_label.configure(text="—")

    def _sync_current_list(self) -> None:
        if not self._current_has_media():
            return
        items = self._current_items()
        ids = tuple(item[0] for item in items)
        if ids != self._sidebar_ids:
            self._sidebar_ids = ids
            for button in self._sidebar_rows.values():
                button.destroy()
            self._sidebar_rows.clear()
            if ids:
                self.empty_label.pack_forget()
            else:
                self.empty_label.configure(text="Нет объектов")
                self.empty_label.pack(pady=24)
            for uid in ids:
                button = ctk.CTkButton(
                    self.list_frame,
                    text=f"#{uid}",
                    anchor="w",
                    height=32,
                    corner_radius=6,
                    command=lambda value=uid: self.select_object(value),
                )
                button.pack(fill="x", padx=4, pady=2)
                self._sidebar_rows[uid] = button
            self._update_sidebar_styles()

        for uid, _box, label, score in items:
            button = self._sidebar_rows.get(uid)
            if button is not None:
                button.configure(text=f"#{uid}  {label}  {score:.2f}")
        self.count_label.configure(
            text=f"{len(items)} объектов" if items else "нет объектов"
        )

    def _update_sidebar_styles(self) -> None:
        for uid, button in self._sidebar_rows.items():
            if uid == self.selected:
                button.configure(
                    fg_color="#5a1d1d",
                    hover_color="#6b2323",
                    text_color="#ff9b9b",
                    border_width=1,
                    border_color=SELECTED,
                )
            else:
                color = color_for(uid)
                button.configure(
                    fg_color=PANEL_2,
                    hover_color="#2c323c",
                    text_color=color,
                    border_width=1,
                    border_color=color,
                )

    # ------------------------------------------------------------------
    # properties / selection
    # ------------------------------------------------------------------

    def _fill_prop_entries(self, box: Box | None) -> None:
        self._props_updating = True
        states = {key: entry.cget("state") for key, entry in self.prop_entries.items()}
        try:
            for entry in self.prop_entries.values():
                entry.configure(state="normal")
            values = (
                [box.x1, box.y1, box.x2, box.y2]
                if box is not None
                else ["", "", "", ""]
            )
            for key, value in zip(("x1", "y1", "x2", "y2"), values):
                entry = self.prop_entries[key]
                entry.delete(0, "end")
                if value != "":
                    entry.insert(0, f"{float(value):.1f}")
        finally:
            for key, state in states.items():
                if state == "disabled":
                    self.prop_entries[key].configure(state="disabled")
            self._props_updating = False

    def _fill_track_id(self, track_id: int | None) -> None:
        self._props_updating = True
        state = self.prop_track_id.cget("state")
        try:
            self.prop_track_id.configure(state="normal")
            self.prop_track_id.delete(0, "end")
            if track_id is not None:
                self.prop_track_id.insert(0, str(track_id))
        finally:
            self.prop_track_id.configure(state=state)
            self._props_updating = False

    def _set_prop_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for entry in self.prop_entries.values():
            entry.configure(state=state)
        self.prop_class_combo.configure(state=state)
        self.prop_apply_btn.configure(state=state)
        id_state = state if self.mode == "video" else "disabled"
        self.prop_track_id.configure(state=id_state)
        self.prop_id_here_btn.configure(state=id_state)
        self.prop_id_next_btn.configure(state=id_state)

    def _refresh_props(self) -> None:
        if self.selected is None:
            self.prop_title.configure(text="Ничего не выбрано")
            self.prop_info.configure(text="Кликните по боксу или строке списка.")
            self.prop_hint.configure(text="")
            self._fill_prop_entries(None)
            self._fill_track_id(None)
            self._set_prop_enabled(False)
            return
        if self.mode == "video":
            track = self.tracks.get(self.selected)
            if track is None:
                self.prop_title.configure(text="Ничего не выбрано")
                self.prop_info.configure(text="")
                self.prop_hint.configure(text="")
                self._fill_prop_entries(None)
                self._fill_track_id(None)
                self._set_prop_enabled(False)
                return
            frames = sorted(track.boxes)
            self.prop_title.configure(text=f"Трек #{track.track_id}")
            self._fill_track_id(track.track_id)
            info = (
                f"{track.label or 'bird'} · кадров: {len(frames)}"
                f" · {frames[0]}–{frames[-1]}" if frames else track.label or "bird"
            )
            self.prop_info.configure(text=info)
            ann = track.boxes.get(self.frame_index)
            if ann is None:
                self._fill_prop_entries(None)
                self._set_prop_enabled(False)
                self.prop_hint.configure(text="На этом кадре трека нет")
                return
            self._fill_prop_entries(ann.box)
            self._set_prop_enabled(True)
            self.prop_class_combo.set(track.label or "bird")
            self.prop_hint.configure(text="")
            return
        if self.mode == "images":
            self._fill_track_id(None)
            entry = self._entry_index()
            if entry is None:
                return
            ann = entry.boxes.get(self.selected)
            if ann is None:
                self.prop_title.configure(text=f"Объект #{self.selected}")
                self.prop_info.configure(text="")
                self.prop_hint.configure(text="Объекта нет на этом изображении")
                self._fill_prop_entries(None)
                self._set_prop_enabled(False)
                return
            self.prop_title.configure(text=f"Объект #{self.selected}")
            self.prop_info.configure(text=f"{ann.label or 'bird'} · score {ann.score:.2f}")
            self._fill_prop_entries(ann.box)
            self._set_prop_enabled(True)
            self.prop_class_combo.set(ann.label or "bird")
            self.prop_hint.configure(text="")

    def select_object(self, uid: int | None) -> None:
        if self._busy:
            return
        if uid is not None and not self._uid_exists(uid):
            return
        self.selected = uid
        if self.mode == "video":
            self.timeline.set_selected(uid)
        self._update_sidebar_styles()
        self._refresh_props()
        self._update_action_states()
        self._redraw_overlays()

    def _uid_exists(self, uid: int) -> bool:
        if self.mode == "video":
            return uid in self.tracks
        if self.mode == "images":
            entry = self._entry_index()
            return entry is not None and uid in entry.boxes
        return False

    def apply_props(self) -> None:
        if self._busy or self._props_updating:
            return
        ann, _label = self._selected_box()
        if ann is None or self.selected is None:
            return
        try:
            x1 = float(self.prop_entries["x1"].get())
            y1 = float(self.prop_entries["y1"].get())
            x2 = float(self.prop_entries["x2"].get())
            y2 = float(self.prop_entries["y2"].get())
        except ValueError:
            messagebox.showerror("Ошибка", "Координаты должны быть числами.")
            return
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1 = max(0.0, min(float(self.width - 1), x1))
        y1 = max(0.0, min(float(self.height - 1), y1))
        x2 = max(x1 + 1.0, min(float(self.width), x2))
        y2 = max(y1 + 1.0, min(float(self.height), y2))
        new_label = self.prop_class_combo.get().strip() or (_label or "bird")
        if new_label not in self.classes:
            ensure_classes(self.classes, [new_label])
            self._set_class_values()
        if (
            abs(ann.box.x1 - x1) < 0.01
            and abs(ann.box.y1 - y1) < 0.01
            and abs(ann.box.x2 - x2) < 0.01
            and abs(ann.box.y2 - y2) < 0.01
            and new_label == (_label or "bird")
        ):
            return
        before = self._snapshot()
        ann.box = Box(x1, y1, x2, y2)
        if self.mode == "video":
            track = self.tracks.get(self.selected)
            if track is not None:
                track.label = new_label
        else:
            ann.label = new_label
        self._append_undo(before)
        self._mark_dirty()
        self._sync_current_list()
        self._refresh_props()
        self._redraw_overlays()
        self._refresh_timeline()

    # ------------------------------------------------------------------
    # undo / dirty state
    # ------------------------------------------------------------------

    def _snapshot(self) -> Any:
        if self.mode == "video":
            return copy.deepcopy(self.tracks)
        if self.mode == "images":
            return copy.deepcopy(self.images)
        return None

    def _restore(self, snapshot: Any) -> None:
        if self.mode == "video":
            self.tracks = snapshot
            if self.selected is not None and self.selected not in self.tracks:
                self.selected = None
        elif self.mode == "images":
            self.images = snapshot
            entry = self._entry_index()
            if entry is None or self.selected not in entry.boxes:
                self.selected = None
        self._auto_fit = self._auto_fit
        self._refresh_timeline()
        self._render()
        self._update_action_states()

    def _append_undo(self, snapshot: Any) -> None:
        self._undo.append(snapshot)
        if len(self._undo) > 25:
            self._undo.pop(0)
        self._redo.clear()
        self._update_action_states()

    def _mark_dirty(self) -> None:
        if not self._dirty:
            self._dirty = True
            self._update_title()

    def undo(self) -> None:
        if self._busy or not self._undo:
            return
        current = self._snapshot()
        snapshot = self._undo.pop()
        self._redo.append(current)
        self._restore(snapshot)
        self._mark_dirty()

    def redo(self) -> None:
        if self._busy or not self._redo:
            return
        current = self._snapshot()
        snapshot = self._redo.pop()
        self._undo.append(current)
        self._restore(snapshot)
        self._mark_dirty()

    def _update_title(self) -> None:
        if self.mode == "video" and self.video_path is not None:
            name = self.video_path.name
        elif self.mode == "images" and self.images:
            name = (
                str(self.image_source_dir)
                if self.image_source_dir is not None
                else self.images[0].path.name
            )
        else:
            name = "Label Editor"
        suffix = " *" if self._dirty else ""
        self.title(f"Label Editor — {name}{suffix}")

    # ------------------------------------------------------------------
    # editing: delete / prolong / fill
    # ------------------------------------------------------------------

    def delete_selected_box(self) -> None:
        if self._busy or self.selected is None:
            return
        if self.mode == "video":
            track = self.tracks.get(self.selected)
            if track is None or self.frame_index not in track.boxes:
                return
            before = self._snapshot()
            del track.boxes[self.frame_index]
            if not track.boxes:
                del self.tracks[self.selected]
                self.selected = None
            self._append_undo(before)
            self._mark_dirty()
            self._refresh_timeline()
            self._render()
            self._update_action_states()
            return
        if self.mode == "images":
            entry = self._entry_index()
            if entry is None or self.selected not in entry.boxes:
                return
            before = self._snapshot()
            entry.boxes.pop(self.selected, None)
            self.selected = None
            self._append_undo(before)
            self._mark_dirty()
            self._render()
            self._update_action_states()

    def delete_selected_track(self) -> None:
        if self._busy or self.mode != "video" or self.selected not in self.tracks:
            return
        before = self._snapshot()
        self.tracks.pop(self.selected, None)
        self.selected = None
        self._append_undo(before)
        self._mark_dirty()
        self._refresh_timeline()
        self._render()
        self._update_action_states()

    def change_track_id(self, scope: str) -> None:
        """Move selected boxes to another track ID.

        scope='frame' moves only the current-frame box; scope='future'
        moves the current and all following boxes of the selected track.
        """
        if self._busy or self.mode != "video" or self.selected is None:
            return
        self.pause()
        source_key = self.selected
        source = self.tracks.get(source_key)
        if source is None or self.frame_index not in source.boxes:
            self._set_status("Сначала выберите бокс на этом кадре")
            return
        text = self.prop_track_id.get().strip()
        try:
            new_id = int(text)
            if new_id < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Ошибка", "ID трека должен быть целым неотрицательным числом."
            )
            return
        old_id = source.track_id
        if new_id == old_id:
            self._set_status("ID трека не изменился")
            return
        if scope == "frame":
            moved_frames = [self.frame_index]
            scope_text = f"только кадр {self.frame_index}"
        else:
            moved_frames = sorted(
                index for index in source.boxes if index >= self.frame_index
            )
            scope_text = f"кадры с {self.frame_index}"
        if not moved_frames:
            return

        target = self.tracks.get(new_id)
        if target is not None:
            conflicts = [index for index in moved_frames if index in target.boxes]
            details = (
                f"Совпадающих кадров: {len(conflicts)}; боксы в них будут заменены."
                if conflicts
                else "Совпадающих кадров нет."
            )
            if not messagebox.askyesno(
                "Изменение ID трека",
                f"Трек #{new_id} уже существует.\n"
                f"Перенести {scope_text} из трека #{old_id} в трек #{new_id}?\n"
                f"{details}",
            ):
                return

        before = self._snapshot()
        moved = {index: source.boxes.pop(index) for index in moved_frames}
        if target is None:
            label = source.label or (self.classes[0] if self.classes else "bird")
            target = VideoTrack(new_id, label, moved)
            self.tracks[new_id] = target
        else:
            target.boxes.update(moved)
            if not target.label:
                target.label = source.label
        if not source.boxes:
            self.tracks.pop(source_key, None)
        self.selected = new_id
        self._append_undo(before)
        self._mark_dirty()
        self._refresh_timeline()
        self._render()
        self._update_action_states()
        self._set_status(
            f"ID трека #{old_id} → #{new_id}: {scope_text}, "
            f"перенесено кадров: {len(moved_frames)}"
        )
        self.prop_hint.configure(text="ID изменён. Ctrl+Z — отменить.")

    def prolong_track(self, direction: int) -> None:
        if self._busy or self.mode != "video" or self.selected is None:
            return
        self.pause()
        track = self.tracks.get(self.selected)
        if track is None:
            return
        current = track.boxes.get(self.frame_index)
        if current is None:
            return
        target = self.frame_index + direction
        if target < 0 or target >= self.frame_count:
            return
        if target in track.boxes:
            self.step_video(target - self.frame_index)
            return
        before = self._snapshot()
        track.boxes[target] = AnnBox(Box(current.box.x1, current.box.y1, current.box.x2, current.box.y2), current.score)
        self._append_undo(before)
        self._mark_dirty()
        self.frame_index = target
        self._render()
        self._refresh_timeline()
        self._update_action_states()

    def fill_selected_track(self) -> None:
        if self._busy or self.mode != "video" or self.selected not in self.tracks:
            return
        self.pause()
        track = self.tracks[self.selected]
        if len(track.boxes) < 2:
            self._set_status("Для заполнения нужно минимум два бокса")
            return
        before = self._snapshot()
        if not fill_track_gaps(track):
            self._set_status("Промежутков между боксами нет")
            return
        self._append_undo(before)
        self._mark_dirty()
        self._refresh_timeline()
        self._render()

    # ------------------------------------------------------------------
    # canvas interactions
    # ------------------------------------------------------------------

    def _on_canvas_wheel(self, event, direction: int) -> None:
        if not self._current_has_media():
            return
        if self._view_scale is None:
            self._fit_view()
        assert self._view_scale is not None
        ix, iy = self._screen_to_image(event.x, event.y)
        factor = 1.22 if direction > 0 else 1.0 / 1.22
        new_scale = max(0.01, min(100.0, self._view_scale * factor))
        self._view_scale = new_scale
        self._view_ox = event.x - ix * new_scale
        self._view_oy = event.y - iy * new_scale
        self._auto_fit = False
        self._render(sync_ui=False)

    def _on_pan_press(self, event) -> None:
        if not self._current_has_media() or self._busy:
            return
        self.video_canvas.focus_set()
        self._pan = {
            "x": event.x,
            "y": event.y,
            "ox": self._view_ox,
            "oy": self._view_oy,
        }

    def _on_pan_motion(self, event) -> None:
        if self._pan is None:
            return
        self._view_ox = self._pan["ox"] + event.x - self._pan["x"]
        self._view_oy = self._pan["oy"] + event.y - self._pan["y"]
        self._auto_fit = False
        self._render(sync_ui=False)

    def _on_pan_release(self, _event) -> None:
        self._pan = None

    def _handle_at(self, screen_x: float, screen_y: float) -> str | None:
        ann, _label = self._selected_box()
        if ann is None:
            return None
        x1, y1, x2, y2 = self._screen_box(ann.box)
        if x2 - x1 < 14 or y2 - y1 < 14:
            return None
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        handles = {
            "nw": (x1, y1),
            "n": (cx, y1),
            "ne": (x2, y1),
            "e": (x2, cy),
            "se": (x2, y2),
            "s": (cx, y2),
            "sw": (x1, y2),
            "w": (x1, cy),
        }
        for name, (hx, hy) in handles.items():
            if abs(screen_x - hx) <= 7 and abs(screen_y - hy) <= 7:
                return name
        return None

    def _box_at(self, image_x: float, image_y: float) -> int | None:
        matches: list[tuple[float, int]] = []
        for uid, box, _label, _score in self._current_items():
            if box.x1 <= image_x <= box.x2 and box.y1 <= image_y <= box.y2:
                matches.append((box.width * box.height, uid))
        if not matches:
            return None
        matches.sort()
        return matches[0][1]

    @staticmethod
    def _resize_box(original: Box, handle: str, x: float, y: float, width: int, height: int) -> Box:
        x1, y1, x2, y2 = original.x1, original.y1, original.x2, original.y2
        if "w" in handle:
            x1 = min(max(0.0, x), x2 - 2.0)
        if "e" in handle:
            x2 = max(min(float(width), x), x1 + 2.0)
        if "n" in handle:
            y1 = min(max(0.0, y), y2 - 2.0)
        if "s" in handle:
            y2 = max(min(float(height), y), y1 + 2.0)
        x1 = max(0.0, min(float(width - 1), x1))
        y1 = max(0.0, min(float(height - 1), y1))
        x2 = max(x1 + 1.0, min(float(width), x2))
        y2 = max(y1 + 1.0, min(float(height), y2))
        return Box(x1, y1, x2, y2)

    def _on_canvas_press(self, event) -> None:
        if not self._current_has_media() or self._busy:
            return
        self.video_canvas.focus_set()
        self.pause()
        ix, iy = self._screen_to_image(event.x, event.y)
        if self._tool == "select":
            handle = self._handle_at(event.x, event.y)
            if handle is not None:
                ann, _label = self._selected_box()
                if ann is not None:
                    self._drag = {
                        "kind": "resize",
                        "handle": handle,
                        "original": Box(ann.box.x1, ann.box.y1, ann.box.x2, ann.box.y2),
                        "before": self._snapshot(),
                    }
                    return
            uid = self._box_at(ix, iy)
            if uid is not None:
                self.select_object(uid)
                ann, _label = self._selected_box()
                if ann is not None:
                    self._drag = {
                        "kind": "move",
                        "offset_x": ix - ann.box.x1,
                        "offset_y": iy - ann.box.y1,
                        "size": (ann.box.width, ann.box.height),
                        "before": self._snapshot(),
                    }
                return
            self.select_object(None)
            return
        if self._tool in ("new", "into_track"):
            self._drag = {
                "kind": "create",
                "start": (ix, iy),
                "current": Box(ix, iy, ix, iy),
                "before": self._snapshot(),
            }
            self._redraw_overlays()
            return
        if self._tool in ("region_into_track", "region_new_track"):
            self._drag = {
                "kind": "region",
                "start": (ix, iy),
                "current": Box(ix, iy, ix, iy),
                "target": (
                    "into" if self._tool == "region_into_track" else "new"
                ),
            }
            self._redraw_overlays()

    def _on_canvas_motion(self, event) -> None:
        if self._drag is None or self._busy:
            return
        ix, iy = self._screen_to_image(event.x, event.y)
        kind = self._drag["kind"]
        if kind == "move":
            ann, _label = self._selected_box()
            if ann is None:
                return
            width, height = self._drag["size"]
            x1 = max(0.0, min(float(self.width - 1), ix - self._drag["offset_x"]))
            y1 = max(0.0, min(float(self.height - 1), iy - self._drag["offset_y"]))
            x1 = min(x1, max(0.0, self.width - width))
            y1 = min(y1, max(0.0, self.height - height))
            ann.box = Box(x1, y1, x1 + width, y1 + height)
            self._redraw_overlays()
            return
        if kind == "resize":
            ann, _label = self._selected_box()
            if ann is None:
                return
            ann.box = self._resize_box(
                self._drag["original"], self._drag["handle"], ix, iy, self.width, self.height
            )
            self._redraw_overlays()
            return
        if kind in ("create", "region"):
            sx, sy = self._drag["start"]
            sx = min(max(0.0, sx), float(self.width))
            sy = min(max(0.0, sy), float(self.height))
            ix = min(max(0.0, ix), float(self.width))
            iy = min(max(0.0, iy), float(self.height))
            self._drag["current"] = Box(
                min(sx, ix), min(sy, iy), max(sx, ix), max(sy, iy)
            )
            self._redraw_overlays()

    def _on_canvas_release(self, event) -> None:
        drag = self._drag
        if drag is None or self._busy:
            return
        self._drag = None
        kind = drag["kind"]
        if kind in ("move", "resize"):
            before = drag.get("before")
            ann, _label = self._selected_box()
            if ann is not None and before is not None:
                if self._snapshot_differs(before):
                    self._append_undo(before)
                    self._mark_dirty()
            self._render(sync_ui=True)
            return
        if kind == "create":
            box = drag["current"]
            if box.width < 2 or box.height < 2:
                self._redraw_overlays()
                return
            self._create_box(box, drag.get("before"))
            return
        if kind == "region":
            box = drag["current"]
            if box.width < 4 or box.height < 4:
                self._redraw_overlays()
                return
            self._redraw_overlays()
            self._start_region_inference(box, drag.get("target", "auto"))

    def _snapshot_differs(self, snapshot: Any) -> bool:
        # Snapshot objects are deep copies; tuple equality of repr is enough
        # to avoid pushing no-op drags while staying independent of widget state.
        return repr(snapshot) != repr(self._snapshot())

    def _create_box(self, box: Box, before: Any) -> None:
        box = Box(
            max(0.0, min(float(self.width), box.x1)),
            max(0.0, min(float(self.height), box.y1)),
            max(0.0, min(float(self.width), box.x2)),
            max(0.0, min(float(self.height), box.y2)),
        )
        label = self.class_combo.get().strip() or (self.classes[0] if self.classes else "bird")
        ensure_classes(self.classes, [label])
        self._set_class_values()
        if self.mode == "video":
            if self._tool == "into_track" and self.selected in self.tracks:
                track = self.tracks[self.selected]
                label = track.label or label
                if before is None:
                    before = self._snapshot()
                track.boxes[self.frame_index] = AnnBox(box, 1.0)
                uid = self.selected
            else:
                uid = max(self.tracks.keys(), default=-1) + 1
                self.tracks[uid] = VideoTrack(
                    uid, label, {self.frame_index: AnnBox(box, 1.0)}
                )
                self.selected = uid
            if before is not None:
                self._append_undo(before)
            self._mark_dirty()
            self._refresh_timeline()
            self._render()
            return
        if self.mode == "images":
            entry = self._entry_index()
            if entry is None:
                return
            uid = max(entry.boxes.keys(), default=0) + 1
            entry.boxes[uid] = AnnBox(box, 1.0, label)
            self.selected = uid
            if before is not None:
                self._append_undo(before)
            self._mark_dirty()
            self._render()

    # ------------------------------------------------------------------
    # region inference
    # ------------------------------------------------------------------

    def _start_region_inference(self, roi: Box, target: str = "auto") -> None:
        if self._busy or not self._current_has_media():
            return
        self._ensure_frame()
        if self._frame_bgr is None:
            return
        model_text = self.model_entry.get().strip()
        if not model_text:
            messagebox.showerror("Ошибка", "Укажите путь к модели.")
            return
        model_path = Path(model_text).expanduser()
        if not model_path.is_absolute():
            candidate = ROOT / model_path
            if candidate.exists() or not model_path.exists():
                model_path = candidate
        class_spec = self.class_combo.get().strip() or (
            self.classes[0] if self.classes else "bird"
        )
        try:
            conf = float(self.conf_var.get())
            imgsz = int(self.imgsz_combo.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Некорректные conf/imgsz.")
            return
        self.pause()
        job: dict[str, Any] = {
            "mode": self.mode,
            "frame_index": self.frame_index,
            "image_index": self.image_index,
            "image_path": self._entry_index().path if self._entry_index() else None,
            "roi": roi,
            "frame": self._frame_bgr.copy(),
            "model_path": model_path,
            "class_spec": class_spec,
            "conf": conf,
            "imgsz": imgsz,
            "clear": bool(self.replace_var.get()),
            "selected": self.selected,
            "device": self._single_device(),
            "target": target,
        }
        self._start_worker(job, "Нейросеть: разметка области…")

    def _single_device(self) -> str:
        if self._settings.device == "CPU" or not self._gpu_available:
            return "cpu"
        return gpu_device() or "cpu"

    def _batch_devices(self) -> list[str]:
        if self._settings.device == "CPU" or not self._gpu_available:
            return ["cpu"]
        gpu = gpu_device() or "cpu"
        if self._settings.device == "GPU + CPU":
            return [gpu, "cpu"]
        return [gpu]

    def refine_selected(self) -> None:
        if self._busy:
            job = self._pending_job or {}
            if job.get("kind") != "autolabel_video" and "cancel" in job:
                job["cancel"].set()
                self._set_status("Остановка после текущего запроса…")
            return
        model = self._settings.mask_model
        if self.mode == "video" and self.video_masks.get():
            self.pause()
            devices = self._batch_devices()
            device_text = " + ".join(devices)
            frames: dict[int, list[tuple[int, Box]]] = {}
            for uid, track in self.tracks.items():
                for index, ann in track.boxes.items():
                    frames.setdefault(index, []).append((uid, ann.box))
            total = sum(map(len, frames.values()))
            if not total or not messagebox.askyesno(
                "Уточнение всего видео",
                f"{model}: {total} боксов на {len(frames)} кадрах. Устройство: {device_text}.\n"
                + (
                    "На CPU это может занять часы.\n"
                    if devices == ["cpu"]
                    else "Будут одновременно использоваться GPU и CPU.\n"
                    if len(devices) > 1
                    else "Будет использоваться GPU.\n"
                )
                + "При первом запуске модель скачается. При остановке все правки прохода будут отброшены. Продолжить?",
            ):
                return
            job = dict(
                video=self.video_path, frames=frames, total=total, sam=model,
                devices=devices, device=device_text, cancel=threading.Event(),
            )
            self._start_worker(job, f"{model}: подготовка модели и видео…")
            return
        ann, _ = self._selected_box()
        if self._busy or ann is None:
            return
        self.pause()
        self._ensure_frame()
        if self._frame_bgr is None:
            return
        job = dict(mode=self.mode, frame_index=self.frame_index, selected=self.selected,
                   image_path=self._entry_index().path if self._entry_index() else None,
                   frame=self._frame_bgr.copy(), prompt=ann.box, sam=model,
                   device=self._single_device())
        self._start_worker(job, f"{model}: уточнение границ по маске…")

    def _cancel_current_job(self) -> None:
        job = self._pending_job
        if not self._busy or not job or "cancel" not in job:
            return
        job["cancel"].set()
        if job.get("kind") == "autolabel_video":
            self._set_status("Остановка авторазметки…")
        else:
            self._set_status("Остановка после текущего запроса…")

    def _start_worker(self, job: dict[str, Any], status: str) -> None:
        self._pending_job = job
        self._busy = True
        self._batch_started = None
        if "cancel" in job:
            self.progress.configure(mode="determinate")
            self.progress.set(0)
            self.progress_text.configure(text="0% · оценка…")
        else:
            self.progress.configure(mode="indeterminate")
            self.progress.start()
            self.progress_text.configure(text="")
        self._set_status(status)
        self._update_action_states()
        self._redraw_overlays()
        self._worker = threading.Thread(target=self._run_region_worker, args=(job,), daemon=True)
        self._worker.start()
        self.after(60, self._poll_worker)

    def _refine_video(self, job: dict[str, Any]) -> dict[tuple[int, int], Box]:
        devices = job.get("devices") or [job.get("device", "cpu")]
        if len(devices) == 1:
            return self._refine_video_single(job, devices[0])
        return self._refine_video_parallel(job, devices)

    def _refine_video_single(
        self, job: dict[str, Any], device: str
    ) -> dict[tuple[int, int], Box]:
        changes = {}
        cap = cv2.VideoCapture(str(job["video"]))
        done = 0
        try:
            for index in range(max(job["frames"]) + 1):
                if job["cancel"].is_set():
                    return {}
                if not cap.grab():
                    raise IOError(f"Не удалось прочитать кадр {index + 1}")
                if index not in job["frames"]:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise IOError(f"Не удалось декодировать кадр {index + 1}")
                for uid, old in job["frames"][index]:
                    if job["cancel"].is_set():
                        return {}
                    box = refine_box(frame, old, job["sam"], device)
                    if box is not None and box != old:
                        changes[uid, index] = box
                    done += 1
                    self._queue.put(("mask_progress", done, index))
            return changes
        finally:
            cap.release()

    def _refine_video_parallel(
        self, job: dict[str, Any], devices: list[str]
    ) -> dict[tuple[int, int], Box]:
        """Decode frames once and share them between the CPU and GPU workers."""
        changes: dict[tuple[int, int], Box] = {}
        errors: list[BaseException] = []
        cancel = job["cancel"]
        frame_queue: queue.Queue = queue.Queue(maxsize=max(2, len(devices) * 2))
        producer_done = threading.Event()
        lock = threading.Lock()
        done = 0

        def producer() -> None:
            cap = cv2.VideoCapture(str(job["video"]))
            try:
                for index in range(max(job["frames"]) + 1):
                    if cancel.is_set():
                        break
                    if not cap.grab():
                        raise IOError(f"Не удалось прочитать кадр {index + 1}")
                    if index not in job["frames"]:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise IOError(f"Не удалось декодировать кадр {index + 1}")
                    while not cancel.is_set():
                        try:
                            frame_queue.put((index, frame, job["frames"][index]), timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                errors.append(exc)
                cancel.set()
            finally:
                producer_done.set()
                cap.release()

        def worker(device: str) -> None:
            nonlocal done
            try:
                while not cancel.is_set():
                    try:
                        item = frame_queue.get(timeout=0.1)
                    except queue.Empty:
                        if producer_done.is_set():
                            break
                        continue
                    index, frame, boxes = item
                    for uid, old in boxes:
                        if cancel.is_set():
                            break
                        box = refine_box(frame, old, job["sam"], device)
                        with lock:
                            if box is not None and box != old:
                                changes[uid, index] = box
                            done += 1
                            completed = done
                        self._queue.put(("mask_progress", completed, index))
            except BaseException as exc:
                errors.append(exc)
                cancel.set()

        threads = [threading.Thread(target=producer, daemon=True)]
        threads.extend(threading.Thread(target=worker, args=(device,), daemon=True) for device in devices)
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        if cancel.is_set():
            return {}
        return changes

    def _run_region_worker(self, job: dict[str, Any]) -> None:
        try:
            if job.get("kind") == "autolabel_video":
                try:
                    self._run_autolabel_worker(job)
                except BaseException as exc:
                    self._queue.put(("autolabel_error", job, str(exc)))
                return
            if "cancel" in job:
                self._queue.put(("video_masks", job, self._refine_video(job)))
                return
            if "prompt" in job:
                box = refine_box(job["frame"], job["prompt"], job["sam"], job.get("device"))
                self._queue.put(("region_done", job, box))
                return
            device = job.get("device") or "cpu"
            try:
                detections = detect_region(
                    job["frame"],
                    job["roi"],
                    model_path=job["model_path"],
                    class_spec=job["class_spec"],
                    conf=job["conf"],
                    imgsz=job["imgsz"],
                    device=device,
                )
            except Exception:
                if device == "cpu":
                    raise
                job["region_fallback"] = True
                detections = detect_region(
                    job["frame"],
                    job["roi"],
                    model_path=job["model_path"],
                    class_spec=job["class_spec"],
                    conf=job["conf"],
                    imgsz=job["imgsz"],
                    device="cpu",
                )
            else:
                if not detections and device != "cpu":
                    job["region_fallback"] = True
                    detections = detect_region(
                        job["frame"],
                        job["roi"],
                        model_path=job["model_path"],
                        class_spec=job["class_spec"],
                        conf=job["conf"],
                        imgsz=job["imgsz"],
                        device="cpu",
                    )
        except BaseException as exc:  # SystemExit from class resolution
            self._queue.put(("region_error", str(exc)))
        else:
            self._queue.put(("region_done", job, detections))

    def _run_autolabel_worker(self, job: dict[str, Any]) -> None:
        """Run the same ``label-autolabel`` pipeline in a child process."""
        cancel = job["cancel"]
        command = [
            sys.executable,
            "-m",
            "label_editor.autolabel",
            str(job["video"]),
            "--out",
            str(job["out_dir"]),
            "--model",
            str(job["model"]),
            "--classes",
            str(job["classes"]),
            "--conf",
            f"{float(job['conf']):.4f}",
            "--imgsz",
            str(int(job["imgsz"])),
            "--device",
            str(job["device"]),
            "--stride",
            str(int(job["stride"])),
            "--batch-size",
            str(int(job["batch_size"])),
            "--no-preview",
        ]
        if job.get("background_filter"):
            command.append("--background-filter")
        if job.get("overwrite"):
            command.append("--overwrite")
        env = os.environ.copy()
        source = str(ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = source + (os.pathsep + existing if existing else "")
        env["PYTHONUNBUFFERED"] = "1"
        try:
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except Exception as exc:
            self._queue.put(("autolabel_error", job, str(exc)))
            return

        lines: queue.Queue[str | None] = queue.Queue()

        def reader() -> None:
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        tail: list[str] = []
        while True:
            if cancel.is_set():
                try:
                    process.terminate()
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                except Exception:
                    pass
                self._queue.put(("autolabel_done", job, {"cancelled": True}))
                return
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                break
            stripped = line.rstrip()
            if stripped:
                tail.append(stripped)
                if len(tail) > 60:
                    tail = tail[-60:]
            match = _AUTOLABEL_PROGRESS_RE.match(line)
            if match:
                self._queue.put(
                    (
                        "autolabel_progress",
                        job,
                        int(match.group(1)),
                        int(match.group(2)),
                        float(match.group(3)),
                    )
                )
            elif (
                stripped.startswith("[video]")
                or stripped.startswith("  background filter:")
                or stripped.startswith("  done:")
            ):
                self._queue.put(("autolabel_log", job, stripped))
        returncode = process.wait()
        if cancel.is_set():
            self._queue.put(("autolabel_done", job, {"cancelled": True}))
            return
        if returncode != 0:
            detail = "\n".join(tail[-30:]) or f"код выхода {returncode}"
            self._queue.put(("autolabel_error", job, detail))
            return
        self._queue.put(("autolabel_done", job, {"cancelled": False}))

    def _poll_worker(self) -> None:
        while True:
            try:
                message = self._queue.get_nowait()
            except queue.Empty:
                break
            if message[0] == "mask_progress":
                job = self._pending_job
                if job and not job["cancel"].is_set():
                    done = message[1]
                    total = job["total"]
                    fraction = min(1.0, done / total)
                    self.progress.set(fraction)
                    if self._batch_started is None:
                        self._batch_started = time.monotonic()
                    elapsed = time.monotonic() - self._batch_started
                    if done and elapsed >= 0.05:
                        eta = elapsed * (total - done) / done
                        progress_text = f"{fraction * 100:.0f}% · осталось ~{_format_eta(eta)}"
                    else:
                        progress_text = f"{fraction * 100:.0f}% · оценка…"
                    self.progress_text.configure(text=progress_text)
                    self._set_status(
                        f"{job['sam']} · {job['device']} · кадр {message[2]+1} · "
                        f"боксов {done}/{total}"
                    )
            elif message[0] == "video_masks":
                job, changes = message[1:]
                self._finish_inference()
                if job["cancel"].is_set() or self.video_path != job["video"]:
                    self._set_status("Обработка остановлена, разметка не изменена")
                elif changes:
                    self._append_undo(self._snapshot())
                    for (uid, index), box in changes.items():
                        self.tracks[uid].boxes[index].box = box
                    self._mark_dirty()
                    self._refresh_timeline()
                    self._render(sync_ui=True)
                    self._set_status(f"{job['sam']}: изменено {len(changes)} из {job['total']} боксов · Ctrl+Z — отменить")
                else:
                    self._set_status("Обработка завершена без изменений")
            elif message[0] == "region_done":
                self._on_region_done(message[1], message[2])
            elif message[0] == "region_error":
                self._on_region_error(message[1])
            elif message[0] == "autolabel_progress":
                job, frame_idx, _keyframes, fps = message[1:]
                total = max(1, int(job.get("frame_count") or 0))
                fraction = min(1.0, max(0.0, frame_idx / total))
                self.progress.set(fraction)
                if fps > 0:
                    eta = max(0.0, (total - frame_idx) / fps)
                    progress_text = (
                        f"{fraction * 100:.0f}% · осталось ~{_format_eta(eta)}"
                    )
                else:
                    progress_text = f"{fraction * 100:.0f}%"
                self.progress_text.configure(text=progress_text)
                self._set_status(
                    f"Авторазметка: {Path(str(job['model'])).name} · "
                    f"{frame_idx}/{total} кадров · {fps:.1f} fps"
                )
            elif message[0] == "autolabel_log":
                self._set_status(str(message[2])[:240])
            elif message[0] == "autolabel_done":
                self._on_autolabel_done(message[1], message[2])
            elif message[0] == "autolabel_error":
                self._on_autolabel_error(message[1], message[2])
        if self._busy:
            self.after(60, self._poll_worker)

    def _finish_inference(self) -> None:
        self._busy = False
        self._worker = None
        self._pending_job = None
        self._batch_started = None
        self.progress.stop()
        self.progress.set(0)
        self.progress_text.configure(text="")
        self._update_action_states()

    def _on_region_error(self, error: str) -> None:
        self._finish_inference()
        messagebox.showerror("Ошибка нейросети", error)
        self._set_status(f"Ошибка нейросети: {error}")
        self._redraw_overlays()

    def _on_autolabel_error(self, job: dict[str, Any], error: str) -> None:
        self._finish_inference()
        messagebox.showerror(
            "Ошибка авторазметки",
            f"Авторазметка всего видео не выполнена:\n{error}",
        )
        self._set_status(f"Ошибка авторазметки: {error[:200]}")

    def _on_autolabel_done(self, job: dict[str, Any], result: dict[str, Any]) -> None:
        self._finish_inference()
        if result.get("cancelled"):
            self._set_status(
                "Авторазметка остановлена. Файлы результата могут быть неполными."
            )
            return
        out_dir = Path(job["out_dir"])
        tracks_path = out_dir / "tracks.json"
        if not tracks_path.exists():
            messagebox.showerror(
                "Авторазметка",
                f"Прогон завершён, но файл разметки не найден:\n{tracks_path}",
            )
            self._set_status(
                f"Авторазметка завершена, но tracks.json не найден: {tracks_path}"
            )
            return
        if not job.get("load_result"):
            self._set_status(f"Авторазметка завершена. Результат: {out_dir}")
            return
        if self._has_annotations():
            if self._dirty:
                answer = messagebox.askyesnocancel(
                    "Несохранённые изменения",
                    "Сохранить текущую разметку перед загрузкой результата?",
                )
                if answer is None:
                    self._set_status(
                        f"Результат сохранён, но не загружен: {tracks_path}"
                    )
                    return
                if answer:
                    self.save(False)
                    if self._dirty:
                        self._set_status(
                            "Сохранение не удалось — результат не загружен"
                        )
                        return
            if not messagebox.askyesno(
                "Заменить разметку?",
                "Загрузить новую разметку в редактор и заменить текущую?",
            ):
                self._set_status(
                    f"Результат сохранён, но не загружен: {tracks_path}"
                )
                return
        try:
            self._load_labels_from_path(tracks_path, announce=False)
            self._use_full_video_settings(job)
        except Exception as exc:
            messagebox.showerror("Ошибка загрузки результата", str(exc))
            self._set_status(f"Результат не загружен: {exc}")
            return
        self._set_status(
            f"Авторазметка загружена: {tracks_path} · треков: {len(self.tracks)}"
        )

    def _use_full_video_settings(self, job: dict[str, Any]) -> None:
        """Make the top bar reflect the model/parameters of the loaded run."""
        model = str(job.get("model", "")).strip()
        if model:
            self.model_entry.set(model)
        try:
            conf = float(job.get("conf", self.conf_var.get()))
        except (TypeError, ValueError):
            conf = float(self.conf_var.get())
        self.conf_var.set(conf)
        self.conf_slider.set(conf)
        self._on_conf(conf)
        self.imgsz_combo.set(str(job.get("imgsz", self.imgsz_combo.get())))
        classes = str(job.get("classes", "")).strip()
        if classes and "," not in classes and classes.lower() != "all":
            self.class_combo.set(classes)

    def _on_region_done(self, job: dict[str, Any], detections: list[Any] | Box | None) -> None:
        self._finish_inference()
        if job.get("mode") != self.mode or (
            self.mode == "video" and job.get("frame_index") != self.frame_index
        ):
            self._set_status("Разметка области устарела (кадр изменился)")
            self._redraw_overlays()
            return
        if self.mode == "images":
            entry = self._entry_index()
            if entry is None or entry.path != job.get("image_path"):
                self._set_status("Разметка области устарела (изображение изменилось)")
                self._redraw_overlays()
                return
        if "prompt" in job:
            ann, _ = self._selected_box()
            if ann is None or self.selected != job["selected"] or ann.box != job["prompt"]:
                self._set_status("Выделение изменилось, маска не применена")
            elif detections is None:
                self._set_status("Подходящей маски нет, бокс не изменён")
            elif ann.box == detections:
                self._set_status("Бокс уже совпадает с границами маски")
            else:
                assert isinstance(detections, Box)
                self._append_undo(self._snapshot())
                ann.box = detections
                self._mark_dirty()
                self._sync_current_list()
                self._refresh_props()
                self._set_status(f"Бокс уточнён по маске {job['sam']} · Ctrl+Z — отменить")
            self._redraw_overlays()
            return
        assert isinstance(detections, list)
        before = self._snapshot()
        target = job.get("target", "auto")
        if self.mode == "video":
            selected, stats = reannotate_video(
                self.tracks,
                job["frame_index"],
                job["roi"],
                detections,
                clear=bool(job.get("clear", True)),
                selected=job.get("selected"),
                target=target,
            )
            self.selected = selected
            ensure_classes(self.classes, (track.label for track in self.tracks.values()))
        else:
            entry = self._entry_index()
            assert entry is not None
            selected, stats = reannotate_image_boxes(
                entry.boxes,
                job["roi"],
                detections,
                clear=bool(job.get("clear", True)),
                selected=job.get("selected"),
                target=target,
            )
            self.selected = selected
            ensure_classes(
                self.classes,
                (ann.label for item in self.images for ann in item.boxes.values()),
            )
        self._set_class_values()
        changed = any(stats.get(key, 0) for key in ("added", "updated", "removed"))
        if changed:
            self._append_undo(before)
            self._mark_dirty()
        self._set_tool("select")
        self._refresh_timeline()
        self._render()
        self._update_action_states()
        if target == "into":
            summary = (
                f"NN (в существующие): найдено {len(detections)} · "
                f"обновлено {stats.get('updated', 0)} · "
                f"удалено {stats.get('removed', 0)} · "
                f"пропущено {stats.get('skipped', 0)}"
            )
        elif target == "new":
            label = "новые треки" if self.mode == "video" else "новые рамки"
            summary = (
                f"NN ({label}): найдено {len(detections)} · "
                f"+{stats.get('added', 0)} новых · "
                f"удалено {stats.get('removed', 0)} · "
                f"пропущено {stats.get('skipped', 0)}"
            )
        else:
            summary = (
                f"NN: найдено {len(detections)} · +{stats['added']} новых · "
                f"обновлено {stats['updated']} · удалено {stats['removed']}"
            )
        self._set_status(
            summary
            + (" · GPU не дал детекций — повтор на CPU" if job.get("region_fallback") else "")
        )

    def run_full_frame(self) -> None:
        if self._busy or not self._current_has_media():
            return
        self._ensure_frame()
        if self._frame_bgr is None:
            return
        roi = Box(0.0, 0.0, float(self.width), float(self.height))
        self._start_region_inference(roi)

    # ------------------------------------------------------------------
    # transport / navigation
    # ------------------------------------------------------------------

    def _on_conf(self, value: float) -> None:
        self.conf_label.configure(text=f"{value:.2f}")

    def _has_any_boxes(self) -> bool:
        return self._has_annotations()

    def _model_values(self) -> list[str]:
        values = list(YOLO_MODELS)
        for path in [*self._user_models, *self._model_presets]:
            if path and path not in values:
                values.append(path)
        return values

    def _on_model_selected(self, value: str) -> None:
        preset = self._model_presets.get(value.strip())
        if preset is None:
            return
        class_spec = str(preset.get("classes", "")).strip()
        names = (
            [token.strip() for token in class_spec.split(",") if token.strip()]
            if class_spec and class_spec.lower() != "all"
            else []
        )
        if names:
            if not self._has_any_boxes():
                self.classes = list(dict.fromkeys(names))
            else:
                ensure_classes(self.classes, names)
            self._set_class_values()
            self.class_combo.set(names[0])
        conf = preset.get("conf")
        if conf is not None:
            self.conf_var.set(float(conf))
            self.conf_slider.set(float(conf))
            self._on_conf(float(conf))
        imgsz = preset.get("imgsz")
        if imgsz:
            self.imgsz_combo.set(str(imgsz))
        self._set_status(
            f"Модель: {preset.get('name', Path(value).name)} · пресет из настроек"
        )

    def _update_time_label(self) -> None:
        if self.mode != "video":
            return
        seconds = self.frame_index / self.fps if self.fps else 0.0
        duration = self.frame_count / self.fps if self.fps else 0.0
        self.time_label.configure(text=f"{fmt_time(seconds)} / {fmt_time(duration)}")

    def _update_image_label(self) -> None:
        if self.mode != "images" or not self.images:
            return
        entry = self._entry_index()
        name = entry.cvat_name if entry is not None else ""
        self.image_label.configure(
            text=f"{self.image_index + 1} / {len(self.images)} · {name}"
        )

    def _speed(self) -> float:
        try:
            return float(self.speed_combo.get().replace("×", ""))
        except ValueError:
            return 1.0

    def _on_speed(self, _value=None) -> None:
        if self.playing:
            self._play_anchor_time = time.monotonic()
            self._play_anchor_frame = float(self.frame_index)

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self.mode != "video" or self._busy or self.frame_count <= 0:
            return
        if self.frame_index >= self.frame_count - 1:
            self.frame_index = 0
        self.playing = True
        self._play_anchor_time = time.monotonic()
        self._play_anchor_frame = float(self.frame_index)
        self.play_btn.configure(text="⏸")
        self._play_tick()

    def pause(self) -> None:
        was_playing = self.playing
        self.playing = False
        if self._play_after is not None:
            try:
                self.after_cancel(self._play_after)
            except tk.TclError:
                pass
            self._play_after = None
        if hasattr(self, "play_btn"):
            self.play_btn.configure(text="▶")
        if was_playing and self._current_has_media():
            self._render()

    def _play_tick(self) -> None:
        if not self.playing:
            return
        started = time.monotonic()
        speed = self._speed()
        target = self._play_anchor_frame + (started - self._play_anchor_time) * self.fps * speed
        index = int(target)
        if index >= self.frame_count:
            if self.loop_switch.get():
                self._play_anchor_time = started
                self._play_anchor_frame = 0.0
                index = 0
            else:
                self.frame_index = self.frame_count - 1
                self._render(sync_ui=False)
                self.pause()
                return
        if index != self.frame_index:
            self.frame_index = index
            self._render(sync_ui=False)
        elapsed = time.monotonic() - started
        delay = max(1, int(1000.0 / max(1e-3, self.fps * speed) - elapsed * 1000))
        self._play_after = self.after(delay, self._play_tick)

    def step_video(self, delta: int) -> None:
        if self.mode != "video" or self._busy or self.frame_count <= 0:
            return
        self.pause()
        self.frame_index = max(0, min(self.frame_count - 1, self.frame_index + delta))
        self._render()

    def _key_step(self, delta: int, shift: bool):
        if self._is_typing():
            return None
        if self.mode == "video":
            self.step_video(delta)
        elif self.mode == "images":
            self.step_image(delta)
        return "break"

    def step_image(self, delta: int) -> None:
        if self.mode != "images" or self._busy or not self.images:
            return
        new_index = max(0, min(len(self.images) - 1, self.image_index + delta))
        if new_index == self.image_index:
            return
        self.image_index = new_index
        self.selected = None
        entry = self._entry_index()
        if entry is not None:
            self.width = entry.width
            self.height = entry.height
        self._auto_fit = True
        self._view_scale = None
        self._render()
        self._update_image_label()

    def _key_home_end(self, home: bool):
        if self._is_typing():
            return None
        if self.mode == "video":
            self.pause()
            self.frame_index = 0 if home else self.frame_count - 1
            self._render()
        elif self.mode == "images":
            self.step_image(-10_000 if home else 10_000)
        return "break"

    def _key_delete(self):
        if self._is_typing():
            return None
        self.delete_selected_box()
        return "break"

    def _key_escape(self):
        if self._is_typing():
            return None
        if self._drag is not None:
            before = self._drag.get("before")
            kind = self._drag.get("kind")
            self._drag = None
            if before is not None and kind in ("move", "resize"):
                self._restore(before)
                return "break"
            self._redraw_overlays()
        elif self._tool != "select":
            # With persistent drawing tools Esc is the natural way back to
            # selection mode.
            self._set_tool("select")
        else:
            self.select_object(None)
        return "break"

    def _key_space(self, _event=None):
        if self._is_typing():
            return None
        self.toggle_play()
        return "break"

    def _key_undo(self, redo: bool):
        if self._is_typing():
            return None
        if redo:
            self.redo()
        else:
            self.undo()
        return "break"

    def _key_fit(self):
        if self._is_typing():
            return None
        self.fit_view()
        return "break"

    def _key_tool(self, tool: str):
        if self._is_typing():
            return None
        if self._busy:
            return "break"
        if tool == "into_track" and self.mode != "video":
            return "break"
        self._set_tool(tool)
        return "break"

    def _key_save(self, save_as: bool):
        self.save(save_as)
        return "break"

    def _is_typing(self) -> bool:
        widget = self.focus_get()
        if widget is None:
            return False
        return widget.winfo_class() in (
            "Entry",
            "TEntry",
            "TCombobox",
            "Text",
            "Spinbox",
            "TSpinbox",
        )

    # ------------------------------------------------------------------
    # tool + status
    # ------------------------------------------------------------------

    def _set_tool(self, tool: str) -> None:
        if self._busy and tool != "select":
            return
        if tool == "into_track" and self.mode != "video":
            return
        self._tool = tool
        self._drag = None
        for name, button in self._tool_buttons.items():
            active = name == tool
            button.configure(
                fg_color=ACCENT if active else PANEL_2,
                hover_color="#2457c5" if active else "#2c323c",
            )
        self.video_canvas.configure(
            cursor=(
                "crosshair"
                if tool
                in (
                    "new",
                    "into_track",
                    "region_into_track",
                    "region_new_track",
                )
                else "arrow"
            )
        )
        try:
            self.video_canvas.focus_set()
        except tk.TclError:
            pass

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    # ------------------------------------------------------------------
    # saving
    # ------------------------------------------------------------------

    def _default_out_dir(self) -> Path:
        if self.mode == "video" and self.video_path is not None:
            return self.video_path.parent / f"{self.video_path.stem}_autolabel"
        if self.mode == "images" and self.images:
            if self.image_source_dir is not None:
                return self.image_source_dir / "autolabel"
            return self.images[0].path.parent / f"{self.images[0].path.stem}_autolabel"
        return Path.cwd() / "autolabel"

    def save(self, save_as: bool) -> bool:
        if self._busy or not self._current_has_media():
            return False
        if save_as:
            initial = self.out_dir or self._default_out_dir()
            if not initial.exists():
                initial = initial.parent if initial.parent.exists() else Path.cwd()
            selected = filedialog.askdirectory(
                title="Куда сохранить разметку", initialdir=str(initial)
            )
            if not selected:
                return False
            self.out_dir = Path(selected)
        if self.out_dir is None:
            self.out_dir = self._default_out_dir()
        try:
            if self.mode == "video":
                assert self.video_path is not None
                summary = save_video_annotations(
                    self.out_dir,
                    video_path=self.video_path,
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    frame_count=self.frame_count,
                    tracks=self.tracks,
                    classes=self.classes,
                )
            else:
                summary = save_image_annotations(
                    self.out_dir,
                    task_name=self.image_task_name,
                    entries=self.images,
                    classes=self.classes,
                )
        except Exception as exc:
            messagebox.showerror("Ошибка сохранения", str(exc))
            return False
        self._set_class_values()
        self._dirty = False
        self._update_title()
        self._set_status(f"Сохранено: {self.out_dir} · {summary}")
        self._update_action_states()
        return True

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        if self._busy:
            return
        if not self._confirm_discard():
            return
        self.pause()
        if self._tips is not None:
            self._tips.close()
        self._release_cap()
        self.destroy()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Редактор авторазметки фото и видео")
    parser.add_argument("media", nargs="?", help="видео, фото или папка с изображениями")
    parser.add_argument("--labels", help="JSON или CVAT XML с разметкой")
    parser.add_argument("--frame", type=int, default=0, help="стартовый кадр/изображение")
    args = parser.parse_args(argv)
    if args.labels and not args.media:
        parser.error("--labels требует указать media")

    app = App()
    if args.media:
        labels = Path(args.labels).expanduser() if args.labels else None
        media = Path(args.media).expanduser()
        app.after(200, lambda: app.load_path(media, labels, args.frame))
    app.mainloop()


if __name__ == "__main__":
    main()
