"""Small, non-focus-stealing tooltips for Tk/CustomTkinter widgets."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from typing import Any


TooltipText = str | Callable[[], str]


class TooltipManager:
    """One reusable tooltip window for an application or a dialog."""

    def __init__(
        self,
        root: tk.Misc,
        delay_ms: int = 500,
        hide_delay_ms: int = 140,
    ) -> None:
        self.root = root
        self.delay_ms = delay_ms
        self.hide_delay_ms = hide_delay_ms
        self._texts: dict[str, tuple[tk.Misc, Callable[[], str]]] = {}
        self._show_after: str | None = None
        self._hide_after: str | None = None
        self._owner_key: str | None = None
        self._pointer = (0, 0)
        self._tip: tk.Toplevel | None = None
        self._label: tk.Label | None = None
        self._bind_root(root)

    def _bind_root(self, root: tk.Misc) -> None:
        root.bind("<ButtonPress>", self._hide_event, add="+")
        root.bind("<KeyPress>", self._hide_event, add="+")
        root.bind("<Destroy>", self._root_destroyed, add="+")

    def _root_destroyed(self, event: Any) -> None:
        if event.widget is self.root:
            self.close()

    def attach(self, widget: tk.Misc, text: TooltipText) -> None:
        provider: Callable[[], str]
        if callable(text):
            provider = text
        else:
            value = str(text)
            provider = lambda: value
        for child in self._descendants(widget):
            key = str(child)
            self._texts[key] = (child, provider)
            child.bind("<Enter>", self._on_enter, add="+")
            child.bind("<Leave>", self._on_leave, add="+")
            child.bind("<ButtonPress>", self._on_press, add="+")

    def _descendants(self, widget: tk.Misc):
        yield widget
        try:
            children = widget.winfo_children()
        except tk.TclError:
            return
        for child in children:
            yield from self._descendants(child)

    def _cancel_show(self) -> None:
        if self._show_after is not None:
            try:
                self.root.after_cancel(self._show_after)
            except tk.TclError:
                pass
            self._show_after = None

    def _cancel_hide(self) -> None:
        if self._hide_after is not None:
            try:
                self.root.after_cancel(self._hide_after)
            except tk.TclError:
                pass
            self._hide_after = None

    def _on_enter(self, event: Any) -> None:
        key = str(event.widget)
        entry = self._texts.get(key)
        if entry is None:
            return
        self._cancel_hide()
        self._owner_key = key
        self._pointer = (int(event.x_root), int(event.y_root))
        self._cancel_show()
        if self._tip is not None:
            # Moving between internal CTk children should keep the tooltip
            # visible but update it for the new owner.
            self._refresh()
            return
        self._show_after = self.root.after(self.delay_ms, self._maybe_show)

    def _on_leave(self, _event: Any) -> None:
        self._cancel_show()
        self._cancel_hide()
        self._hide_after = self.root.after(self.hide_delay_ms, self.hide)

    def _on_press(self, _event: Any) -> None:
        self.hide()

    def _hide_event(self, _event: Any) -> None:
        self.hide()

    def _maybe_show(self) -> None:
        self._show_after = None
        self._refresh()

    def _refresh(self) -> None:
        if self._owner_key is None:
            return
        entry = self._texts.get(self._owner_key)
        if entry is None:
            self.hide()
            return
        widget, provider = entry
        try:
            if not widget.winfo_exists() or not widget.winfo_ismapped():
                self.hide()
                return
            text = provider()
        except Exception:
            self.hide()
            return
        if not text:
            self.hide()
            return
        self._ensure_window()
        assert self._label is not None and self._tip is not None
        self._label.configure(text=text)
        self._tip.update_idletasks()
        width = max(1, self._tip.winfo_reqwidth())
        height = max(1, self._tip.winfo_reqheight())
        screen_w = self._tip.winfo_screenwidth()
        screen_h = self._tip.winfo_screenheight()
        x = self._pointer[0] + 14
        y = self._pointer[1] + 20
        if x + width > screen_w - 8:
            x = self._pointer[0] - width - 12
        if y + height > screen_h - 8:
            y = self._pointer[1] - height - 12
        x = max(8, min(x, max(8, screen_w - width - 8)))
        y = max(8, min(y, max(8, screen_h - height - 8)))
        self._tip.geometry(f"+{x}+{y}")
        self._tip.deiconify()
        self._tip.lift()

    def _ensure_window(self) -> None:
        if self._tip is not None and self._tip.winfo_exists():
            return
        tip = tk.Toplevel(self.root)
        tip.withdraw()
        tip.overrideredirect(True)
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass
        tip.configure(bg="#2a303c")
        label = tk.Label(
            tip,
            text="",
            bg="#242a35",
            fg="#e7ebf3",
            font=("DejaVu Sans", 10),
            justify="left",
            anchor="w",
            padx=9,
            pady=6,
            wraplength=360,
        )
        label.pack(padx=1, pady=1)
        self._tip = tip
        self._label = label

    def hide(self) -> None:
        self._cancel_show()
        self._cancel_hide()
        self._owner_key = None
        if self._tip is not None:
            try:
                self._tip.withdraw()
            except tk.TclError:
                self._tip = None
                self._label = None

    def close(self) -> None:
        self._cancel_show()
        self._cancel_hide()
        self._owner_key = None
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
        self._tip = None
        self._label = None
