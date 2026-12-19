"""Dialog for running the full-video YOLO auto-label pass from the UI."""

from __future__ import annotations

import re
import tkinter as tk
from collections.abc import Callable, Sequence
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

BG = "#0f1115"
PANEL = "#171a21"
PANEL_2 = "#222731"
MUTED = "#8b93a3"


class FullVideoDialog(ctk.CTkToplevel):
    """Collect the options that mirror the ``label-autolabel`` CLI."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        video_path: Path,
        frame_count: int,
        model: str,
        classes: str,
        conf: float,
        imgsz: str,
        device_text: str,
        default_out: Path,
        model_choices: Sequence[str],
        imgsz_choices: Sequence[str],
        model_presets: dict[str, dict[str, object]] | None,
        current_out_dir: Path | None,
        on_start: Callable[[dict[str, object]], None],
    ) -> None:
        super().__init__(master)
        self.video_path = video_path
        self.frame_count = frame_count
        self._on_start = on_start
        self._current_out_dir = current_out_dir
        self._model_values = list(dict.fromkeys([*model_choices, model]))
        self._imgsz_values = list(dict.fromkeys([*imgsz_choices, imgsz]))
        self._model_presets = model_presets or {}
        self._auto_out_text = str(default_out)

        self.title("Авторазметка всего видео")
        self.geometry("760x680")
        self.minsize(640, 560)
        self.configure(fg_color=BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.bind("<Escape>", lambda _e: self._cancel())

        ctk.CTkLabel(
            self,
            text="Авторазметка всего видео",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=18, pady=(16, 4))
        ctk.CTkLabel(
            self,
            text=(
                f"{video_path.name} · {frame_count} кадров · устройство: {device_text}\n"
                "Это тот же прогон, что и CLI label-autolabel: детектор + трекер по всем кадрам. "
                "Результат сохраняется в новую папку; текущая разметка на диске не перезаписывается."
            ),
            text_color=MUTED,
            justify="left",
            wraplength=710,
            anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 12))

        form = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=8)
        form.pack(fill="x", padx=14, pady=(0, 10))
        form.grid_columnconfigure(1, weight=1)

        def row_label(row: int, text: str) -> None:
            ctk.CTkLabel(form, text=text, anchor="w", text_color=MUTED).grid(
                row=row, column=0, sticky="w", padx=(12, 10), pady=5
            )

        row_label(0, "Модель YOLO")
        self.model_combo = ctk.CTkComboBox(
            form,
            values=self._model_values,
            width=520,
            state="normal",
            command=self._on_model_changed,
        )
        self.model_combo.set(model)
        self.model_combo.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=5)

        row_label(1, "Классы")
        self.classes_entry = ctk.CTkEntry(form)
        self.classes_entry.insert(0, classes)
        self.classes_entry.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=5)
        ctk.CTkLabel(
            form,
            text="bird, myclass, список через запятую или all",
            text_color="#6f7786",
            anchor="w",
            font=ctk.CTkFont(size=10),
        ).grid(row=2, column=1, sticky="w", padx=(1, 12), pady=(0, 3))

        row_label(3, "Порог уверенности")
        self.conf_entry = ctk.CTkEntry(form, width=110)
        self.conf_entry.insert(0, f"{conf:.2f}")
        self.conf_entry.grid(row=3, column=1, sticky="w", padx=(0, 12), pady=5)

        row_label(4, "Разрешение (imgsz)")
        self.imgsz_combo = ctk.CTkComboBox(
            form, values=self._imgsz_values, width=130, state="normal"
        )
        self.imgsz_combo.set(imgsz)
        self.imgsz_combo.grid(row=4, column=1, sticky="w", padx=(0, 12), pady=5)

        row_label(5, "Шаг кадров (stride)")
        self.stride_entry = ctk.CTkEntry(form, width=110)
        self.stride_entry.insert(0, "2")
        self.stride_entry.grid(row=5, column=1, sticky="w", padx=(0, 12), pady=5)
        self.stride_entry.bind("<KeyRelease>", lambda _e: self._update_auto_out())

        row_label(6, "Размер батча")
        self.batch_entry = ctk.CTkEntry(form, width=110)
        self.batch_entry.insert(0, "1")
        self.batch_entry.grid(row=6, column=1, sticky="w", padx=(0, 12), pady=5)

        row_label(7, "Фильтр фона")
        self.bg_switch = ctk.CTkSwitch(form, text="Убирать статичные и крупные ложные треки")
        self.bg_switch.select()
        self.bg_switch.grid(row=7, column=1, sticky="w", padx=(0, 12), pady=5)

        row_label(8, "Папка результата")
        out_row = ctk.CTkFrame(form, fg_color="transparent")
        out_row.grid(row=8, column=1, sticky="ew", padx=(0, 12), pady=5)
        out_row.grid_columnconfigure(0, weight=1)
        self.out_entry = ctk.CTkEntry(out_row)
        self.out_entry.insert(0, str(default_out))
        self.out_entry.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(
            out_row,
            text="…",
            width=32,
            command=self._choose_out_dir,
            fg_color=PANEL_2,
            hover_color="#2c323c",
        ).grid(row=0, column=1, padx=(6, 0))

        row_label(9, "После завершения")
        self.load_switch = ctk.CTkSwitch(form, text="Загрузить результат в редактор")
        self.load_switch.select()
        self.load_switch.grid(row=9, column=1, sticky="w", padx=(0, 12), pady=(5, 10))

        ctk.CTkLabel(
            self,
            text=(
                "Если весов модели нет, они будут скачаны при запуске. "
                "Свои модели можно положить в ~/.config/label-editor/models/. "
                "Для 4 ГБ VRAM оставьте batch = 1; при нехватке памяти выберите CPU "
                "в Настройки → Вычисления."
            ),
            text_color=MUTED,
            justify="left",
            wraplength=710,
            anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 12))

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", padx=14, pady=(0, 14))
        ctk.CTkButton(bottom, text="Отмена", width=100, command=self._cancel).pack(side="right")
        ctk.CTkButton(bottom, text="Запустить", width=130, command=self._start).pack(
            side="right", padx=(0, 8)
        )
        self.grab_set()

    def _on_model_changed(self, value: str) -> None:
        """Apply a user model preset, if one is configured."""
        preset = self._model_presets.get(value.strip())
        if preset is not None:
            class_spec = str(preset.get("classes", "")).strip()
            if class_spec:
                self.classes_entry.delete(0, "end")
                self.classes_entry.insert(0, class_spec)
            conf = preset.get("conf")
            if conf is not None:
                self.conf_entry.delete(0, "end")
                self.conf_entry.insert(0, f"{float(conf):.2f}")
            imgsz = preset.get("imgsz")
            if imgsz is not None:
                self.imgsz_combo.set(str(imgsz))
        self._update_auto_out()

    def _update_auto_out(self) -> None:
        current = self.out_entry.get().strip()
        if current != self._auto_out_text:
            return
        try:
            stride = max(1, int(self.stride_entry.get().strip()))
        except ValueError:
            stride = 2
        model = self.model_combo.get().strip() or "model"
        slug = re.sub(r'[\\/:*?"<>|]+', "_", Path(model).stem).strip(" .") or "model"
        base = self.video_path.parent / f"{self.video_path.stem}_autolabel_{slug}_stride{stride}"
        candidate = base
        index = 2
        while candidate.exists():
            candidate = base.with_name(f"{base.name}_{index}")
            index += 1
        text = str(candidate)
        self.out_entry.delete(0, "end")
        self.out_entry.insert(0, text)
        self._auto_out_text = text

    def _choose_out_dir(self) -> None:
        current = self.out_entry.get().strip()
        start = Path(current).expanduser() if current else self.video_path.parent
        if start.is_file():
            start = start.parent
        chosen = filedialog.askdirectory(
            title="Выберите папку для результата",
            initialdir=str(start if start.exists() else self.video_path.parent),
            parent=self,
        )
        if chosen:
            self.out_entry.delete(0, "end")
            self.out_entry.insert(0, chosen)

    def _start(self) -> None:
        model = self.model_combo.get().strip()
        classes = self.classes_entry.get().strip()
        if not model:
            messagebox.showerror("Ошибка", "Укажите модель YOLO.", parent=self)
            return
        if not classes:
            messagebox.showerror("Ошибка", "Укажите классы (bird, myclass, all или список).", parent=self)
            return
        try:
            conf = float(self.conf_entry.get().strip())
            imgsz = int(self.imgsz_combo.get().strip())
            stride = int(self.stride_entry.get().strip())
            batch = int(self.batch_entry.get().strip())
        except ValueError:
            messagebox.showerror("Ошибка", "conf, imgsz, stride и batch должны быть числами.", parent=self)
            return
        if not (0.0 < conf <= 1.0) or imgsz <= 0 or stride < 1 or batch < 1:
            messagebox.showerror("Ошибка", "Проверьте диапазоны conf/imgsz/stride/batch.", parent=self)
            return
        out_text = self.out_entry.get().strip()
        if not out_text:
            messagebox.showerror("Ошибка", "Укажите папку результата.", parent=self)
            return
        out_dir = Path(out_text).expanduser().resolve()
        if out_dir.is_file():
            messagebox.showerror("Ошибка", "Путь результата — это файл, а не папка.", parent=self)
            return
        overwrite = False
        if self._current_out_dir is not None:
            try:
                if out_dir == self._current_out_dir.resolve():
                    messagebox.showwarning(
                        "Текущая разметка",
                        "Выбрана папка текущей разметки. Она будет перезаписана новой разметкой.",
                        parent=self,
                    )
                    if not messagebox.askyesno(
                        "Продолжить?",
                        "Перезаписать папку текущей разметки?",
                        parent=self,
                    ):
                        return
                    overwrite = True
            except OSError:
                pass
        if out_dir.exists() and not overwrite:
            if not messagebox.askyesno(
                "Папка уже существует",
                f"Папка уже существует:\n{out_dir}\n\nПерезаписать файлы в ней?",
                parent=self,
            ):
                return
            overwrite = True
        options: dict[str, object] = {
            "model": model,
            "classes": classes,
            "conf": conf,
            "imgsz": imgsz,
            "stride": stride,
            "batch_size": batch,
            "background_filter": bool(self.bg_switch.get()),
            "out_dir": out_dir,
            "overwrite": overwrite,
            "load_result": bool(self.load_switch.get()),
        }
        self._on_start(options)
        self.destroy()

    def _cancel(self) -> None:
        self.destroy()
