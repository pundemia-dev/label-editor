"""Cross-platform mouse-wheel binding (Tk 8.6 on X11 uses Button-4/5)."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable

Handler = Callable[[object, int], None]


def bind_wheel(
    widget: tk.Misc,
    handler: Handler,
    on_horizontal: Handler | None = None,
) -> None:
    """Call handler(event, direction) with direction=+1 up/left, -1 down/right.

    All bindings return ``"break"`` so Tk does not fall through to a class
    binding (e.g. scrolling an enclosing window). On X11 the horizontal wheel
    (Button-6/7) is bound to ``on_horizontal`` when provided and supported by
    the Tk build.
    """

    def dispatch(callback: Handler, direction: int):
        def wrapped(event):
            callback(event, direction)
            return "break"

        return wrapped

    if widget.tk.call("tk", "windowingsystem") == "x11":
        widget.bind("<Button-4>", dispatch(handler, 1))
        widget.bind("<Button-5>", dispatch(handler, -1))
        if on_horizontal is not None:
            # Tk 8.6 often rejects button numbers above 5, so the horizontal
            # wheel is best-effort (it works on builds that accept them).
            for sequence, direction in (
                ("<Button-6>", 1),
                ("<Button-7>", -1),
            ):
                try:
                    widget.bind(sequence, dispatch(on_horizontal, direction))
                except tk.TclError:
                    pass
    else:
        def on_mouse_wheel(event):
            handler(event, 1 if event.delta > 0 else -1)
            return "break"

        widget.bind("<MouseWheel>", on_mouse_wheel)
