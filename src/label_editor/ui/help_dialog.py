"""Short in-app help and current keyboard shortcut reference."""

from __future__ import annotations

import tkinter as tk

import customtkinter as ctk

from ..keymap import ACTIONS, Keymap

BG = "#0f1115"
PANEL = "#171a21"


class HelpDialog(ctk.CTkToplevel):
    def __init__(self, master: tk.Misc, keymap: Keymap) -> None:
        super().__init__(master)
        self.title("Справка — Label Editor")
        self.geometry("780x720")
        self.minsize(620, 500)
        self.configure(fg_color=BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _e: self.destroy())

        ctk.CTkLabel(
            self,
            text="Справка",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(14, 6))
        box = ctk.CTkTextbox(self, fg_color=PANEL, wrap="word")
        box.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        box.insert("1.0", self._build_text(keymap))
        box.configure(state="disabled")
        ctk.CTkButton(self, text="Закрыть", width=120, command=self.destroy).pack(
            pady=(0, 12)
        )
        self.grab_set()

    def _build_text(self, keymap: Keymap) -> str:
        lines: list[str] = []
        lines.extend(
            [
                "С ЧЕГО НАЧАТЬ",
                "1. Откройте видео, изображение или папку с фото.",
                "2. Готовая разметка подхватится автоматически, если лежит рядом.",
                "3. Исправьте рамки и треки, затем сохраните разметку.",
                "",
                "РАМКА, ТРЕК, ID",
                "Рамка — прямоугольник на одном кадре. Трек — набор рамок одного объекта на разных кадрах.",
                "«Новый бокс» создаёт на видео новый трек. «Бокс в выбранный трек» добавляет рамку в уже выбранный трек.",
                "«Только этот кадр» переносит рамку в другой ID только здесь; «Этот и следующие» — здесь и на следующих кадрах.",
                "",
                "ДВЕ НЕЙРОСЕТИ",
                "YOLO ищет объекты и меняет только текущий кадр/фото: «Область → …» или «Весь кадр → NN».",
                "«Разметить всё видео…» запускает YOLO-детектор с трекером по всем кадрам и сохраняет результат в новую папку; это тот же прогон, что и CLI label-autolabel.",
                "«Область → в треки» обновляет только существующие треки, «Область → новые треки» создаёт новые.",
                "SAM уточняет границы рамки по маске: один бокс или пакетно «Всё видео».",
                "Модель маски и устройство (GPU/CPU) выбираются в «Настройках».",
                "Свои модели можно положить в ~/.config/label-editor/models/, а пресеты — в models.json.",
                "",
                "МЫШЬ И ТАЙМЛАЙН",
                "ЛКМ — выбрать/перетащить рамку, ручки — изменить размер.",
                "ПКМ или средняя кнопка — панорама, колесо — масштаб.",
                "Таймлайн: верхняя линейка — перемотка, клик по дорожке — выбор трека.",
                "Перемотка по линейке притягивается к началам и концам треков; удерживайте Ctrl, чтобы отключить магнит.",
                "Колесо — переключение текущего кадра с магнитом к краям треков (Ctrl отключает магнит); Shift+колесо — вверх/вниз по дорожкам; горизонтальное колесо — прокрутка окна; Alt+колесо — масштаб времени.",
                "Двойной клик по линейке — сбросить масштаб таймлайна.",
                "",
                "ГОРЯЧИЕ КЛАВИШИ",
            ]
        )
        current_category = None
        for action in ACTIONS:
            if action.category != current_category:
                current_category = action.category
                lines.append(f"\n{current_category}:")
            key = keymap.display(action.action_id)
            lines.append(f"  {action.title} — {key}")
            lines.append(f"    {action.description}")
        lines.extend(
            [
                "",
                "Клавиши работают вне текстовых полей. В полях координат Enter применяет изменения.",
                "Esc закреплён за отменой перетаскивания, выходом из инструмента и снятием выделения.",
                "Клавиши можно переназначить: Настройки → Клавиши.",
            ]
        )
        return "\n".join(lines)
