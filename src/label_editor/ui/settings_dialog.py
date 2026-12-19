"""Settings window: SAM model, compute device and remappable shortcuts."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from tkinter import messagebox

import customtkinter as ctk

from ..keymap import (
    ACTION_BY_ID,
    ACTIONS,
    Keymap,
    chord_from_event,
    default_bindings,
    display_chord,
    parse_chord,
)
from ..settings import Settings

BG = "#0f1115"
PANEL = "#171a21"
PANEL_2 = "#222731"
MUTED = "#8b93a3"


def _chip(value: str, platform: str) -> str:
    return display_chord(value, platform) if value else "не назначено"


class KeyCaptureDialog(ctk.CTkToplevel):
    """Wait for one key combination and return its canonical chord."""

    def __init__(self, master: tk.Misc, platform: str, current: str = "") -> None:
        super().__init__(master)
        self.platform = platform
        self.result: str | None = None
        self.title("Назначить клавишу")
        self.geometry("430x145")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.bind("<KeyPress>", self._on_key)

        ctk.CTkLabel(
            self,
            text="Нажмите нужное сочетание клавиш",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(pady=(18, 5))
        ctk.CTkLabel(
            self,
            text=(
                f"Сейчас: {_chip(current, platform)}\n"
                "Esc — отмена. Одиночные Shift/Ctrl не считаются клавишей."
            ),
            text_color=MUTED,
            justify="center",
        ).pack(pady=(0, 10))
        ctk.CTkButton(self, text="Отмена", width=120, command=self._cancel).pack()
        self.after(50, self._focus_me)
        self.grab_set()

    def _focus_me(self) -> None:
        try:
            self.focus_force()
        except tk.TclError:
            pass

    def _on_key(self, event: tk.Event) -> str:
        if event.keysym == "Escape" and not (int(event.state) & 0x0001):
            self._cancel()
            return "break"
        chord = chord_from_event(event, self.platform)
        if chord is None:
            return "break"
        try:
            chord = parse_chord(chord, self.platform)
        except ValueError:
            return "break"
        if not chord:
            return "break"
        self.result = chord
        self.destroy()
        return "break"

    def _cancel(self) -> None:
        self.result = None
        self.destroy()


def capture_chord(parent: tk.Misc, platform: str, current: str = "") -> str | None:
    dialog = KeyCaptureDialog(parent, platform, current)
    parent.wait_window(dialog)
    return dialog.result


class SettingsDialog(ctk.CTkToplevel):
    """Modal settings editor.

    ``on_save`` receives a fully populated :class:`Settings` object.  The
    callback is responsible for persistence and for refreshing the live app.
    """

    def __init__(
        self,
        master: tk.Misc,
        *,
        settings: Settings,
        keymap: Keymap,
        mask_models: Sequence[str],
        device_choices: Sequence[str],
        hardware_text: str,
        on_save: Callable[[Settings], None],
        initial_tab: str | None = None,
    ) -> None:
        super().__init__(master)
        self.platform = keymap.platform
        self._on_save = on_save
        self._mask_models = list(mask_models)
        self._device_choices = list(device_choices)
        self._bindings = dict(keymap.bindings)
        self._rows: dict[str, tuple[ctk.CTkLabel, ctk.CTkButton | None]] = {}
        self._mask_model = settings.mask_model
        self._device = settings.device
        if self._mask_model not in self._mask_models:
            self._mask_model = self._mask_models[0] if self._mask_models else "MobileSAM"
        if self._device not in self._device_choices:
            self._device = self._device_choices[0] if self._device_choices else "CPU"

        self.title("Настройки")
        self.geometry("790x690")
        self.minsize(640, 520)
        self.configure(fg_color=BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.bind("<Escape>", lambda _e: self._cancel())

        ctk.CTkLabel(
            self,
            text="Настройки Label Editor",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=18, pady=(16, 8))

        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        self.tabview.add("Маска")
        self.tabview.add("Вычисления")
        self.tabview.add("Клавиши")
        self._build_mask_tab()
        self._build_compute_tab(hardware_text)
        self._build_keys_tab()
        if initial_tab in ("Маска", "Вычисления", "Клавиши"):
            self.tabview.set(initial_tab)

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", padx=14, pady=(0, 14))
        ctk.CTkButton(
            bottom, text="Сбросить клавиши", width=150, fg_color=PANEL_2, hover_color="#2c323c",
            command=self._reset_bindings,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(bottom, text="Отмена", width=100, command=self._cancel).pack(side="right")
        ctk.CTkButton(bottom, text="Сохранить", width=120, command=self._save).pack(
            side="right", padx=(0, 8)
        )
        self.grab_set()

    # ------------------------------------------------------------------
    # tabs
    # ------------------------------------------------------------------

    def _build_mask_tab(self) -> None:
        tab = self.tabview.tab("Маска")
        ctk.CTkLabel(
            tab,
            text="Модель маски (SAM)",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(18, 6))
        ctk.CTkLabel(
            tab,
            text=(
                "Используется для «Уточнить бокс по маске» и «Уточнить всё видео». "
                "При первом запуске веса скачиваются в корень проекта."
            ),
            text_color=MUTED,
            justify="left",
            wraplength=700,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))
        self.mask_menu = ctk.CTkOptionMenu(
            tab, values=self._mask_models, width=280
        )
        self.mask_menu.set(self._mask_model)
        self.mask_menu.pack(anchor="w", padx=12)

        ctk.CTkLabel(
            tab,
            text=(
                "Способ вычислений и устройство выбираются на вкладке «Вычисления». "
                "Модель маски не влияет на детектор YOLO в верхней панели."
            ),
            text_color=MUTED,
            justify="left",
            wraplength=700,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(24, 0))

    def _build_compute_tab(self, hardware_text: str) -> None:
        tab = self.tabview.tab("Вычисления")
        ctk.CTkLabel(
            tab,
            text="Устройство вычислений",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(18, 6))
        ctk.CTkLabel(
            tab,
            text=hardware_text,
            text_color=MUTED,
            justify="left",
            wraplength=700,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))
        self.device_menu = ctk.CTkOptionMenu(
            tab, values=self._device_choices, width=240
        )
        self.device_menu.set(self._device)
        self.device_menu.pack(anchor="w", padx=12)
        ctk.CTkLabel(
            tab,
            text=(
                "GPU используется для детектора и одиночных масок. "
                "«GPU + CPU» ускоряет только пакетное уточнение масок всего видео: "
                "кадры распределяются между GPU- и CPU-воркерами. "
                "Если GPU не вернул детекций, редактор автоматически повторяет "
                "распознавание области на CPU."
            ),
            text_color=MUTED,
            justify="left",
            wraplength=700,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(18, 0))

    def _build_keys_tab(self) -> None:
        tab = self.tabview.tab("Клавиши")
        top = ctk.CTkLabel(
            tab,
            text=(
                "Клавиши работают вне текстовых полей. Нажмите «Изменить», "
                "чтобы записать новое сочетание. Esc закреплён за отменой перетаскивания "
                "и выходом из инструмента."
            ),
            text_color=MUTED,
            justify="left",
            wraplength=720,
            anchor="w",
        )
        top.pack(fill="x", padx=12, pady=(8, 6))
        holder = ctk.CTkScrollableFrame(tab, fg_color=PANEL, corner_radius=8)
        holder.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        current_category = None
        for action in ACTIONS:
            if action.category != current_category:
                current_category = action.category
                ctk.CTkLabel(
                    holder,
                    text=current_category,
                    font=ctk.CTkFont(size=13, weight="bold"),
                    anchor="w",
                    text_color="#c3cad8",
                ).pack(fill="x", padx=6, pady=(12, 4))
            row = ctk.CTkFrame(holder, fg_color=PANEL_2, corner_radius=6)
            row.pack(fill="x", padx=4, pady=2)
            row.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                row,
                text=action.title,
                anchor="w",
                justify="left",
            ).grid(row=0, column=0, sticky="w", padx=(10, 8), pady=5)
            key_label = ctk.CTkLabel(
                row,
                text=self._chip_for(action.action_id),
                text_color=MUTED,
                width=130,
                anchor="e",
            )
            key_label.grid(row=0, column=1, sticky="e", padx=(0, 6), pady=5)
            edit_btn: ctk.CTkButton | None = None
            if action.fixed:
                ctk.CTkLabel(
                    row, text="закреплено", text_color="#6f7786", width=74
                ).grid(row=0, column=2, padx=(0, 8))
            else:
                edit_btn = ctk.CTkButton(
                    row,
                    text="Изменить",
                    width=74,
                    height=24,
                    fg_color=PANEL,
                    hover_color="#2b3240",
                    command=lambda aid=action.action_id: self._edit(aid),
                )
                edit_btn.grid(row=0, column=2, padx=(0, 4), pady=3)
                ctk.CTkButton(
                    row,
                    text="×",
                    width=28,
                    height=24,
                    fg_color=PANEL,
                    hover_color="#2b3240",
                    command=lambda aid=action.action_id: self._clear(aid),
                ).grid(row=0, column=3, padx=(0, 6), pady=3)
            self._rows[action.action_id] = (key_label, edit_btn)

    def _chip_for(self, action_id: str) -> str:
        return _chip(self._bindings.get(action_id, ""), self.platform)

    def _refresh_row(self, action_id: str) -> None:
        entry = self._rows.get(action_id)
        if entry is None:
            return
        entry[0].configure(text=self._chip_for(action_id))

    # ------------------------------------------------------------------
    # editing shortcuts
    # ------------------------------------------------------------------

    def _edit(self, action_id: str) -> None:
        action = ACTION_BY_ID[action_id]
        if action.fixed:
            return
        captured = capture_chord(
            self, self.platform, self._bindings.get(action_id, "")
        )
        try:
            self.grab_set()
        except tk.TclError:
            pass
        if not captured:
            return
        conflict = self._conflict(action_id, captured)
        if conflict is not None:
            other = ACTION_BY_ID[conflict]
            if other.fixed:
                messagebox.showwarning(
                    "Клавиша закреплена",
                    f"Комбинация уже используется действием «{other.title}» и не может быть заменена.",
                    parent=self,
                )
                return
            if not messagebox.askyesno(
                "Заменить клавишу",
                f"Комбинация уже назначена действию «{other.title}».\n"
                "Снять её у этого действия и назначить новому?",
                parent=self,
            ):
                return
            self._bindings[conflict] = ""
            self._refresh_row(conflict)
        self._bindings[action_id] = captured
        self._refresh_row(action_id)

    def _conflict(self, action_id: str, chord: str) -> str | None:
        for other_id, current in self._bindings.items():
            if other_id != action_id and current and current == chord:
                return other_id
        return None

    def _clear(self, action_id: str) -> None:
        if ACTION_BY_ID[action_id].fixed:
            return
        self._bindings[action_id] = ""
        self._refresh_row(action_id)

    def _reset_bindings(self) -> None:
        if not messagebox.askyesno(
            "Сбросить клавиши",
            "Вернуть все горячие клавиши по умолчанию?",
            parent=self,
        ):
            return
        self._bindings = default_bindings(self.platform)
        for action_id in self._rows:
            self._refresh_row(action_id)

    # ------------------------------------------------------------------
    # save / cancel
    # ------------------------------------------------------------------

    def _save(self) -> None:
        self._mask_model = self.mask_menu.get()
        self._device = self.device_menu.get()
        settings = Settings(
            mask_model=self._mask_model,
            device=self._device,
            bindings=dict(self._bindings),
        )
        try:
            self._on_save(settings)
        except Exception as exc:
            messagebox.showerror("Настройки", f"Не удалось сохранить настройки:\n{exc}", parent=self)
            return
        self.destroy()

    def _cancel(self) -> None:
        self.destroy()
