"""Timeline widget: one lane per concurrently existing track.

The playhead is driven only by the ruler (click/drag with snapping). Clicking a
bar in the lanes selects its track. The mouse wheel steps the active frame with
magnetic snapping (Ctrl disables it), Shift+wheel scrolls lanes vertically,
horizontal wheel pans the time window, and Alt/Option+wheel zooms.
"""

from __future__ import annotations

import bisect
import math
import sys
import tkinter as tk
import tkinter.font as tkfont
from collections.abc import Callable

import customtkinter as ctk

from .analysis import Analysis
from .draw import color_for
from .wheel import bind_wheel

BG = "#14161c"
RULER_BG = "#1a1d24"
GRID = "#222833"
TEXT = "#8b93a3"
PLAYHEAD = "#ff4d4f"
BAR_EDGE = "#0b0d10"
FONT = ("DejaVu Sans", 9)
FONT_SMALL = ("DejaVu Sans", 8)


def _nice_step(span: float, plot_width: int) -> float:
    """Pick a tick step that keeps labels ~70 px apart."""
    target = max(0.2, span * 70.0 / max(plot_width, 1))
    for step in (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600):
        if step >= target:
            return float(step)
    return 900.0


def _fmt_tick(value: float, step: float) -> str:
    if step < 1:
        return f"{value:.1f}"
    total = int(round(value))
    if total >= 60:
        return f"{total // 60}:{total % 60:02d}"
    return str(total)


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, rest = divmod(seconds, 60.0)
    return f"{int(minutes):02d}:{rest:04.1f}"


class Timeline(ctk.CTkFrame):
    RULER_H = 26
    LANE_H = 18
    LANE_GAP = 4
    GUTTER = 8
    RIGHT_PAD = 12
    SNAP_PX = 8.0
    SNAP_HYSTERESIS_PX = 3.0
    SCROLL_SNAP_PX = 10.0

    def __init__(
        self,
        master,
        on_seek: Callable[[float], None],
        on_select: Callable[[int | None], None],
        **kwargs,
    ):
        super().__init__(master, fg_color=BG, corner_radius=8, **kwargs)
        self.on_seek = on_seek
        self.on_select = on_select

        self.analysis: Analysis | None = None
        self.view_start = 0.0
        self.view_end = 1.0
        self.playhead = 0.0
        self.selected: int | None = None

        self._lane_of: dict[int, int] = {}
        self._lane_count = 1
        self._dragging = False
        self._snap_bounds: list[float] = [0.0]
        self._snapped_bound: float | None = None
        self._last_seek_time: float | None = None
        self._text_width_cache: dict[str, int] = {}
        self._playhead_items: list[int] = []
        self._hover_items: list[int] = []
        self._measure_font = tkfont.Font(root=self, font=FONT_SMALL)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.ruler = tk.Canvas(
            self, height=self.RULER_H, bg=RULER_BG, highlightthickness=0, bd=0
        )
        self.lanes = tk.Canvas(
            self, bg=BG, highlightthickness=0, bd=0, cursor="hand2"
        )
        self.vbar = ctk.CTkScrollbar(self, command=self.lanes.yview, width=10)
        self.lanes.configure(yscrollcommand=self.vbar.set)

        self.ruler.grid(row=0, column=0, sticky="ew", padx=(2, 2))
        self.lanes.grid(row=1, column=0, sticky="nsew", padx=(2, 0), pady=(0, 2))
        self.vbar.grid(row=1, column=1, sticky="ns", padx=(2, 4), pady=(0, 2))

        for canvas in (self.ruler, self.lanes):
            canvas.bind("<Configure>", lambda _e: self.redraw())
            canvas.bind("<ButtonPress-1>", self._on_press)
            canvas.bind("<B1-Motion>", self._on_drag)
            canvas.bind("<ButtonRelease-1>", self._on_release)
            bind_wheel(canvas, self._on_wheel, self._on_horizontal_wheel)
            canvas.bind("<Motion>", self._on_hover)
            canvas.bind("<Leave>", lambda _e: self._hide_hover())
        self.ruler.bind("<Double-Button-1>", lambda _e: self.reset_view())

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------

    def set_analysis(
        self, analysis: Analysis | None, preserve_view: bool = False
    ) -> None:
        """Replace the timeline data.

        With ``preserve_view=True`` the zoom/window, vertical scroll position,
        selection and playhead are retained (clamped to the new duration), so
        ordinary refreshes do not jump the user's view.
        """
        old_view = (self.view_start, self.view_end) if preserve_view else None
        old_top = 0.0
        if preserve_view:
            try:
                old_top = max(0.0, float(self.lanes.canvasy(0)))
            except tk.TclError:
                old_top = 0.0
        self.analysis = analysis
        if not preserve_view or analysis is None:
            self.selected = None
            self.playhead = 0.0
        self._assign_lanes()
        duration = analysis.duration if analysis else 0.0
        if preserve_view and analysis is not None and old_view is not None:
            max_duration = max(0.1, duration)
            span = max(0.1, min(old_view[1] - old_view[0], max_duration))
            start = max(0.0, min(old_view[0], max_duration - span))
            self.view_start = start
            self.view_end = start + span
        else:
            self.view_start = 0.0
            self.view_end = max(0.1, duration)
        self.redraw()
        if analysis is not None:
            if preserve_view:
                view_height = max(1, self.lanes.winfo_height())
                content = max(self._content_height(), view_height)
                max_top = max(0.0, content - view_height)
                top = max(0.0, min(old_top, max_top))
                self.lanes.yview_moveto(top / content)
            else:
                self.lanes.yview_moveto(0.0)

    def set_selected(self, track_id: int | None) -> None:
        if track_id == self.selected:
            return
        self.selected = track_id
        self._draw_lanes()

    def set_playhead(self, seconds: float) -> None:
        seconds = max(0.0, seconds)
        if abs(seconds - self.playhead) < 1e-9:
            return
        self.playhead = seconds
        self._update_playhead()

    def reset_view(self) -> None:
        if self.analysis is None:
            return
        self.view_start = 0.0
        self.view_end = max(0.1, self.analysis.duration)
        self.redraw()

    def _assign_lanes(self) -> None:
        self._lane_of = {}
        self._lane_count = 1
        if self.analysis is None:
            self._rebuild_snap_bounds()
            return
        lanes: list[list[tuple[float, float]]] = []
        pad = 0.06
        tracks = sorted(
            self.analysis.tracks.values(), key=lambda t: (t.first_frame, t.track_id)
        )
        for track in tracks:
            spans = [(a - pad, b + pad) for a, b in track.spans]
            for lane_index, lane in enumerate(lanes):
                if all(
                    not (a < b2 and a2 < b) for a, b in spans for a2, b2 in lane
                ):
                    lane.extend(spans)
                    self._lane_of[track.track_id] = lane_index
                    break
            else:
                lanes.append(list(spans))
                self._lane_of[track.track_id] = len(lanes) - 1
        self._lane_count = max(1, len(lanes))
        self._rebuild_snap_bounds()

    def _rebuild_snap_bounds(self) -> None:
        """Magnetic targets: 0, duration and every span edge of every track."""
        bounds = [0.0]
        if self.analysis is not None:
            bounds.append(max(0.0, self.analysis.duration))
            for track in self.analysis.tracks.values():
                for start, end in track.spans:
                    bounds.append(float(start))
                    bounds.append(float(end))
        self._snap_bounds = sorted({value for value in bounds if value >= 0.0})
        self._snapped_bound = None

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------

    def _plot_width(self) -> float:
        return max(10.0, self.lanes.winfo_width() - self.GUTTER - self.RIGHT_PAD)

    def _x(self, seconds: float) -> float:
        span = max(1e-6, self.view_end - self.view_start)
        return self.GUTTER + (seconds - self.view_start) / span * self._plot_width()

    def _time_at(self, x: float) -> float:
        span = max(1e-6, self.view_end - self.view_start)
        return self.view_start + (x - self.GUTTER) / self._plot_width() * span

    def _lane_y(self, lane: int) -> float:
        return self.LANE_GAP + lane * (self.LANE_H + self.LANE_GAP)

    def _content_height(self) -> float:
        return self._lane_count * (self.LANE_H + self.LANE_GAP) + self.LANE_GAP

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------

    def _text_width(self, text: str) -> int:
        width = self._text_width_cache.get(text)
        if width is None:
            width = self._measure_font.measure(text)
            if len(self._text_width_cache) >= 4096:
                self._text_width_cache.clear()
            self._text_width_cache[text] = width
        return width

    def _bar_label_options(self, track) -> list[tuple[str, int]]:
        """Labels in preference order: "name #id", "name", "#id"."""
        name = str(getattr(track, "name", "") or "").strip()
        options: list[tuple[str, int]] = []
        if name:
            text = f"{name} #{track.track_id}"
            options.append((text, self._text_width(text)))
            options.append((name, self._text_width(name)))
        id_text = f"#{track.track_id}"
        options.append((id_text, self._text_width(id_text)))
        return options

    def redraw(self) -> None:
        self._draw_ruler()
        self._draw_lanes()

    def _draw_ruler(self) -> None:
        c = self.ruler
        c.delete("all")
        width = max(1, c.winfo_width())
        height = self.RULER_H
        c.create_rectangle(0, 0, width, height, fill=RULER_BG, outline="")

        plot_width = self._plot_width()
        span = max(1e-6, self.view_end - self.view_start)
        step = _nice_step(span, int(plot_width))
        first = math.floor(self.view_start / step) * step
        tick = first
        while tick <= self.view_end + 1e-9:
            x = self._x(tick)
            if self.GUTTER - 1 <= x <= self.GUTTER + plot_width + 1:
                c.create_line(x, height - 7, x, height, fill=GRID, width=1)
                c.create_text(
                    x + 3,
                    height - 14,
                    text=_fmt_tick(tick, step),
                    fill=TEXT,
                    anchor="w",
                    font=FONT_SMALL,
                )
            tick += step

        c.create_line(0, height - 1, width, height - 1, fill="#2a2f3a")

    def _draw_lanes(self) -> None:
        c = self.lanes
        c.delete("all")
        width = max(1, c.winfo_width())
        view_height = max(1, c.winfo_height())
        content_height = max(self._content_height(), view_height)
        plot_width = self._plot_width()
        c.configure(scrollregion=(0, 0, width, content_height))

        for lane in range(self._lane_count):
            y = self._lane_y(lane)
            c.create_rectangle(
                self.GUTTER,
                y,
                self.GUTTER + plot_width,
                y + self.LANE_H,
                fill="#171a21" if lane % 2 == 0 else "#14161c",
                outline="",
            )

        span = max(1e-6, self.view_end - self.view_start)
        step = _nice_step(span, int(plot_width))
        tick = math.floor(self.view_start / step) * step
        while tick <= self.view_end + 1e-9:
            x = self._x(tick)
            if self.GUTTER - 1 <= x <= self.GUTTER + plot_width + 1:
                c.create_line(x, 0, x, content_height, fill=GRID, width=1)
            tick += step

        if self.analysis is not None:
            for track in self.analysis.tracks.values():
                lane = self._lane_of.get(track.track_id, 0)
                y = self._lane_y(lane)
                is_selected = track.track_id == self.selected
                fill = color_for(track.track_id)
                label_options = self._bar_label_options(track)
                for start, end in track.spans:
                    x1 = max(self.GUTTER, min(self.GUTTER + plot_width, self._x(start)))
                    x2 = max(self.GUTTER, min(self.GUTTER + plot_width, self._x(end)))
                    if x2 - x1 < 1.5:
                        x2 = x1 + 1.5
                    c.create_rectangle(
                        x1,
                        y + 2,
                        x2,
                        y + self.LANE_H - 2,
                        fill=fill,
                        outline="#ffffff" if is_selected else BAR_EDGE,
                        width=2 if is_selected else 1,
                    )
                    available = (x2 - x1) - 6.0
                    if available > 0:
                        for text, text_width in label_options:
                            if text_width <= available:
                                c.create_text(
                                    (x1 + x2) / 2,
                                    y + self.LANE_H / 2,
                                    text=text,
                                    fill="#0b0d10",
                                    font=FONT_SMALL,
                                )
                                break

        self._playhead_items = []
        self._create_playhead_items()

    def _create_playhead_items(self) -> None:
        self.ruler.delete("playhead")
        self.lanes.delete("playhead")
        x = self._x(self.playhead)
        triangle = self.ruler.create_polygon(
            x - 5, self.RULER_H,
            x + 5, self.RULER_H,
            x, self.RULER_H - 7,
            fill=PLAYHEAD,
            outline="",
            tags="playhead",
        )
        ruler_line = self.ruler.create_line(
            x, 0, x, self.RULER_H, fill=PLAYHEAD, width=1, tags="playhead"
        )
        lanes_line = self.lanes.create_line(
            x, 0, x, 1, fill=PLAYHEAD, width=2, tags="playhead"
        )
        self._playhead_items = [
            (self.ruler, triangle),
            (self.ruler, ruler_line),
            (self.lanes, lanes_line),
        ]
        self._update_playhead()

    def _update_playhead(self) -> None:
        if not self._playhead_items:
            return
        plot_width = self._plot_width()
        x = self._x(self.playhead)
        content_height = max(
            self._content_height(), self.lanes.winfo_height(), self.RULER_H
        )
        visible = self.GUTTER - 6 <= x <= self.GUTTER + plot_width + 6
        state = "normal" if visible else "hidden"

        ruler, triangle = self._playhead_items[0]
        ruler.coords(
            triangle, x - 5, self.RULER_H, x + 5, self.RULER_H, x, self.RULER_H - 7
        )
        ruler.itemconfigure(triangle, state=state)

        ruler, line = self._playhead_items[1]
        ruler.coords(line, x, 0, x, self.RULER_H)
        ruler.itemconfigure(line, state=state)

        lanes, line = self._playhead_items[2]
        lanes.coords(line, x, 0, x, content_height)
        lanes.itemconfigure(line, state=state)

    # ------------------------------------------------------------------
    # interaction
    # ------------------------------------------------------------------

    def _snap_seconds(self, raw: float, ctrl: bool) -> float | None:
        """Return a magnetic span edge near ``raw`` (seconds), or None."""
        if ctrl:
            self._snapped_bound = None
            return None
        bounds = self._snap_bounds
        if not bounds:
            self._snapped_bound = None
            return None
        span = max(1e-6, self.view_end - self.view_start)
        px_to_seconds = span / self._plot_width()
        threshold = self.SNAP_PX * px_to_seconds
        hold = (self.SNAP_PX + self.SNAP_HYSTERESIS_PX) * px_to_seconds

        current = self._snapped_bound
        if current is not None:
            if abs(raw - current) <= hold:
                return current
            self._snapped_bound = None

        index = bisect.bisect_left(bounds, raw)
        best: float | None = None
        best_distance = threshold
        for candidate_index in (index - 1, index):
            if 0 <= candidate_index < len(bounds):
                distance = abs(bounds[candidate_index] - raw)
                if distance <= best_distance:
                    best_distance = distance
                    best = bounds[candidate_index]
        self._snapped_bound = best
        return best

    def _seek_to_event(self, event) -> None:
        if self.analysis is None:
            return
        x = event.x
        if x < self.GUTTER or x > self.GUTTER + self._plot_width():
            return
        duration = max(0.0, self.analysis.duration)
        raw = max(0.0, min(duration, self._time_at(x)))
        ctrl = bool(int(getattr(event, "state", 0) or 0) & 0x0004)
        snapped = self._snap_seconds(raw, ctrl)
        seconds = raw if snapped is None else max(0.0, min(duration, snapped))
        # A drag can keep reporting the same magnetic edge many times; avoid
        # asking the editor to re-render the same frame over and over.
        if (
            self._last_seek_time is not None
            and abs(seconds - self._last_seek_time) < 1e-9
        ):
            return
        self._last_seek_time = seconds
        self.playhead = seconds
        self._update_playhead()
        self.on_seek(seconds)

    def _track_at(self, event) -> int | None:
        if self.analysis is None:
            return None
        x = event.x
        if x < self.GUTTER or x > self.GUTTER + self._plot_width():
            return None
        y = self.lanes.canvasy(event.y)
        seconds = self._time_at(x)
        for track_id, lane in self._lane_of.items():
            top = self._lane_y(lane)
            if top <= y <= top + self.LANE_H:
                track = self.analysis.tracks[track_id]
                if any(start <= seconds <= end for start, end in track.spans):
                    return track_id
        return None

    def _on_press(self, event) -> None:
        self._hide_hover()
        self._dragging = True
        self._snapped_bound = None
        self._last_seek_time = None
        if event.widget is self.ruler:
            self._seek_to_event(event)
            return
        if event.widget is self.lanes:
            track_id = self._track_at(event)
            if track_id is not None:
                self.on_select(track_id)

    def _on_drag(self, event) -> None:
        if self._dragging and event.widget is self.ruler:
            self._seek_to_event(event)

    def _on_release(self, _event) -> None:
        self._dragging = False
        self._snapped_bound = None
        self._last_seek_time = None

    def _wheel_anchor_x(self, event) -> float:
        return max(self.GUTTER, min(self.GUTTER + self._plot_width(), event.x))

    def _on_wheel(self, event, direction: int) -> str:
        if self.analysis is None:
            return "break"
        ctrl, shift, zoom_modifier = self._wheel_modifiers(event)
        if zoom_modifier:
            x = self._wheel_anchor_x(event)
            self._zoom(1.3 if direction > 0 else 1 / 1.3, self._time_at(x))
        elif shift:
            self._scroll_lanes(direction)
        else:
            self._wheel_seek(direction, ctrl)
        return "break"

    def _on_horizontal_wheel(self, event, direction: int) -> str:
        if self.analysis is None:
            return "break"
        ctrl, shift, zoom_modifier = self._wheel_modifiers(event)
        if zoom_modifier:
            x = self._wheel_anchor_x(event)
            self._zoom(1.3 if direction > 0 else 1 / 1.3, self._time_at(x))
        elif shift:
            self._scroll_lanes(direction)
        else:
            self._pan(direction, magnetic=not ctrl)
        return "break"

    def _wheel_modifiers(self, event) -> tuple[bool, bool, bool]:
        """Return (ctrl, shift, zoom_modifier) from a Tk wheel event."""
        state = int(getattr(event, "state", 0) or 0)
        ctrl = bool(state & 0x0004)
        shift = bool(state & 0x0001)
        if sys.platform == "darwin":
            # On Aqua, Mod1/Mod2 are Command/Option. Accept either for zoom
            # because Option+wheel is not exposed consistently by Tk.
            zoom_modifier = bool(state & 0x0008) or bool(state & 0x0010)
        else:
            zoom_modifier = bool(state & 0x0008)
        return ctrl, shift, zoom_modifier

    def _has_vertical_overflow(self) -> bool:
        return (
            self._content_height()
            > max(1, self.lanes.winfo_height()) + 0.5
        )

    def _scroll_lanes(self, direction: int) -> None:
        """Scroll the lanes vertically by exactly one lane per wheel notch."""
        canvas = self.lanes
        view_height = max(1, canvas.winfo_height())
        content = max(self._content_height(), view_height)
        max_top = max(0.0, content - view_height)
        if max_top <= 0:
            return
        try:
            top = max(0.0, float(canvas.canvasy(0)))
        except tk.TclError:
            return
        step = self.LANE_H + self.LANE_GAP
        new_top = max(0.0, min(max_top, top - direction * step))
        if abs(new_top - top) < 1e-9:
            return
        canvas.yview_moveto(new_top / content)

    def _snap_view_edge(self, target: float) -> float | None:
        if not self._snap_bounds:
            return None
        span = max(1e-6, self.view_end - self.view_start)
        threshold = self.SCROLL_SNAP_PX * span / self._plot_width()
        index = bisect.bisect_left(self._snap_bounds, target)
        best: float | None = None
        best_distance = threshold
        for candidate_index in (index - 1, index):
            if 0 <= candidate_index < len(self._snap_bounds):
                distance = abs(self._snap_bounds[candidate_index] - target)
                if distance <= best_distance:
                    best_distance = distance
                    best = self._snap_bounds[candidate_index]
        return best

    def _snap_in_direction(self, target: float, moving_later: bool) -> float | None:
        """Magnetic boundary ahead in the wheel's direction of travel."""
        if not self._snap_bounds:
            return None
        span = max(1e-6, self.view_end - self.view_start)
        threshold = self.SNAP_PX * span / self._plot_width()
        if moving_later:
            index = bisect.bisect_left(self._snap_bounds, target)
            if index < len(self._snap_bounds):
                candidate = self._snap_bounds[index]
                if candidate - target <= threshold:
                    return candidate
        else:
            index = bisect.bisect_right(self._snap_bounds, target) - 1
            if index >= 0:
                candidate = self._snap_bounds[index]
                if target - candidate <= threshold:
                    return candidate
        return None

    def _ensure_playhead_visible(self) -> None:
        """Follow the playhead only when it leaves the current view window."""
        if self.analysis is None:
            return
        duration = max(0.1, self.analysis.duration)
        span = self.view_end - self.view_start
        if span <= 0 or span >= duration - 1e-9:
            return
        new_start: float | None = None
        if self.playhead < self.view_start:
            new_start = self.playhead - span * 0.05
        elif self.playhead > self.view_end:
            new_start = self.playhead + span * 0.05 - span
        if new_start is None:
            return
        new_start = max(0.0, min(duration - span, new_start))
        if abs(new_start - self.view_start) < 1e-12:
            return
        self.view_start = new_start
        self.view_end = new_start + span
        self.redraw()

    def _wheel_seek(self, direction: int, ctrl: bool) -> None:
        """Move the active frame by one wheel notch (Ctrl disables snapping)."""
        if self.analysis is None:
            return
        fps = float(getattr(self.analysis, "fps", 0.0) or 0.0)
        if fps <= 0:
            fps = 30.0
        duration = max(0.0, self.analysis.duration)
        if duration <= 0:
            return
        # wheel up/left = previous frame, wheel down/right = next frame
        step = -1.0 if direction > 0 else 1.0
        target = max(0.0, min(duration, self.playhead + step / fps))
        if not ctrl:
            snapped = self._snap_in_direction(target, moving_later=step > 0)
            if snapped is not None:
                target = max(0.0, min(duration, snapped))
        if abs(target - self.playhead) < 1e-9:
            return
        self.playhead = target
        self._update_playhead()
        self._ensure_playhead_visible()
        self.on_seek(target)

    def _pan(self, direction: int, *, magnetic: bool = True) -> None:
        """Pan the time window by 10% of the visible span (direction +1 = left).

        The leading edge snaps to a track start/end unless Ctrl is held.
        """
        if self.analysis is None:
            return
        duration = max(0.1, self.analysis.duration)
        span = self.view_end - self.view_start
        if span <= 0 or span >= duration - 1e-9:
            return
        delta = span * 0.1 * (-1 if direction > 0 else 1)
        start = max(0.0, min(duration - span, self.view_start + delta))
        if magnetic:
            leading = start if direction > 0 else start + span
            snapped = self._snap_view_edge(leading)
            if snapped is not None:
                start = snapped if direction > 0 else snapped - span
                start = max(0.0, min(duration - span, start))
        if abs(start - self.view_start) < 1e-12:
            return
        self.view_start = start
        self.view_end = start + span
        self.redraw()

    def _zoom(self, factor: float, anchor: float) -> None:
        if self.analysis is None:
            return
        duration = max(0.1, self.analysis.duration)
        span = max(1e-6, self.view_end - self.view_start)
        new_span = min(duration, max(0.2, span / factor))
        left = anchor - (anchor - self.view_start) * (new_span / span)
        left = max(0.0, min(duration - new_span, left))
        self.view_start = left
        self.view_end = left + new_span
        self._rebuild_snap_bounds()
        self.redraw()

    def _on_hover(self, event) -> None:
        if self._dragging:
            return
        self._hide_hover()
        if self.analysis is None:
            return
        x = event.x
        if x < self.GUTTER or x > self.GUTTER + self._plot_width():
            return
        seconds = max(0.0, min(self.analysis.duration, self._time_at(x)))
        label = fmt_time(seconds)
        text_id = self.ruler.create_text(
            x + 6,
            10,
            text=label,
            fill="#dfe4ee",
            anchor="w",
            font=FONT_SMALL,
        )
        bbox = self.ruler.bbox(text_id)
        bg_id = None
        if bbox:
            bg_id = self.ruler.create_rectangle(
                bbox[0] - 3,
                bbox[1] - 1,
                bbox[2] + 3,
                bbox[3] + 1,
                fill="#2a303c",
                outline="",
            )
            self.ruler.tag_raise(text_id, bg_id)
        line_id = self.ruler.create_line(
            x, 0, x, self.RULER_H, fill="#6b7385", dash=(2, 3)
        )
        self._hover_items = [item for item in (line_id, bg_id, text_id) if item]

    def _hide_hover(self) -> None:
        for item in self._hover_items:
            try:
                self.ruler.delete(item)
            except tk.TclError:
                pass
        self._hover_items = []
