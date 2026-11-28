"""Tkinter window for Inspection (ADR 0001).

Deliberately thin: it draws state and forwards events to InspectionSession,
which holds all behaviour and is what the tests cover.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from functools import partial

from PIL import Image, ImageTk

from jdas.box import Box
from jdas.inspection import MAX_THRESHOLD, MIN_THRESHOLD, InspectionSession, Scan
from jdas.palette import CANVAS_BG, PALETTE
from jdas.viewport import Viewport

# X11 repeats a held key as press/release pairs; a release only counts if no
# press follows within this many milliseconds.
_KEY_REPEAT_MS = 80
_MANUAL_DASH = (6, 4)
_RESERVE_BADGE = "#d08000"


class InspectionWindow:
    def __init__(self, root: tk.Tk, session: InspectionSession, labels: list[str]):
        self.root = root
        self.session = session
        self.colors = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}
        self.photo: ImageTk.PhotoImage | None = None
        self._shown_key: tuple | None = None
        self.hide_predictions = False
        self._release_job: str | None = None
        self.scan: Scan | None = None  # a search for the nearest Mistake, while it runs

        root.title("jdas inspect")
        root.geometry("1100x800")

        self.status = tk.Label(root, anchor="w", font=("TkDefaultFont", 11, "bold"))
        self.status.pack(fill="x", padx=8, pady=(6, 2))

        self.canvas = tk.Canvas(root, bg=CANVAS_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)

        actions = tk.Frame(root)
        actions.pack(fill="x", padx=8, pady=(2, 8))
        tk.Button(actions, text="◀ Previous (←)", command=self._do(self.go(-1))).pack(side="left")
        tk.Button(actions, text="Next (→) ▶", command=self._do(self.go(+1))).pack(side="left", padx=4)
        tk.Label(actions, text="Threshold (− / +)").pack(side="left", padx=(16, 4), anchor="s")
        self.threshold = tk.DoubleVar(value=session.threshold)
        tk.Scale(
            actions, variable=self.threshold, command=self.on_slider, orient="horizontal",
            from_=MIN_THRESHOLD, to=MAX_THRESHOLD, resolution=0.01, length=260,
            takefocus=0,  # with focus, a Scale would take the arrow keys meant for browsing
        ).pack(side="left")
        tk.Button(actions, text="Close (Esc)", command=root.destroy).pack(side="right")
        self.mistakes_button = None
        if session.has_manual:
            self.mistakes_button = tk.Button(actions, command=self._do(self.toggle_mistakes))
            self.mistakes_button.pack(side="right", padx=4)
        self.tiles_button = None
        if session.can_tile:
            self.tiles_button = tk.Button(actions, command=self._do(session.toggle_tiled))
            self.tiles_button.pack(side="right", padx=4)
        self.mark_button = tk.Button(actions, command=self._do(session.toggle_mark))
        self.mark_button.pack(side="right", padx=4)
        self.manual_button = None
        if session.has_manual:
            self.manual_button = tk.Button(actions, command=self._do(session.toggle_manual))
            self.manual_button.pack(side="right", padx=4)

        hint = "Hold Space to hide Predictions"
        if session.has_manual:
            hint += "    ·    Manual Boxes are dashed, with the Label in italics below"
            hint += "    ·    W shows only the Mistakes"
        if session.can_tile:
            hint += "    ·    T adds Predictions from tiles at full resolution, tagged ▪"
        tk.Label(root, text=hint, fg="gray", anchor="w").pack(fill="x", padx=8, pady=(0, 6))

        self.canvas.bind("<Configure>", lambda _e: self.render())
        for key, action in [
            ("<Right>", self.go(+1)),
            ("<Left>", self.go(-1)),
            ("<plus>", session.raise_threshold),
            ("<equal>", session.raise_threshold),
            ("<KP_Add>", session.raise_threshold),
            ("<minus>", session.lower_threshold),
            ("<KP_Subtract>", session.lower_threshold),
            ("<KeyPress-b>", session.toggle_manual),
            ("<KeyPress-m>", session.toggle_mark),
            ("<KeyPress-w>", self.toggle_mistakes),
            ("<KeyPress-t>", session.toggle_tiled),
        ]:
            root.bind(key, partial(self._on_key, action))
        root.bind("<KeyPress-space>", self.on_space_press)
        root.bind("<KeyRelease-space>", self.on_space_release)
        root.bind("<Escape>", lambda _e: self.on_escape())
        if session.only_mistakes:
            root.after_idle(lambda: self.start_scan(+1, from_current=True))

    def _on_key(self, action: Callable[[], object], _event: tk.Event) -> None:
        self._do(action)()

    def _do(self, action):
        def run():
            if self.scan is not None:  # nothing else while a scan runs; Esc cancels it
                return
            action()
            self.render()

        return run

    def on_escape(self) -> None:
        if self.scan is not None:
            self.scan.cancel()
            self.scan = None
            self.render()
        else:
            self.root.destroy()

    # --- Mistakes: Next and Previous scan for them when Only Mistakes is on

    def go(self, direction: int):
        def move():
            if self.session.only_mistakes:
                self.start_scan(direction)
            elif direction > 0:
                self.session.next()
            else:
                self.session.previous()

        return move

    def toggle_mistakes(self) -> None:
        s = self.session
        s.toggle_only_mistakes()
        if s.only_mistakes and not (s.disagreement and s.disagreement.is_mistake):
            self.start_scan(+1, from_current=True)

    def start_scan(self, direction: int, from_current: bool = False) -> None:
        self.scan = self.session.scan(direction, from_current)
        self._scan_step()

    def _scan_step(self) -> None:
        scan = self.scan
        if scan is None:  # cancelled
            return
        if scan.step():
            self.scan = None
            self.render()
            return
        index, total = scan.progress
        self.status.config(text=f"checking {index} / {total} for Mistakes…    Esc stops", fg="black")
        self.root.after(1, self._scan_step)

    def on_slider(self, value: str) -> None:
        if self.scan is not None:
            self.threshold.set(self.session.threshold)
            return
        if float(value) != self.session.threshold:
            self.session.set_threshold(float(value))
            self.render()

    # --- Space: hide Predictions while held

    def on_space_press(self, _event: tk.Event) -> None:
        if self._release_job is not None:
            self.root.after_cancel(self._release_job)
            self._release_job = None
        if not self.hide_predictions:
            self.hide_predictions = True
            self.render()

    def on_space_release(self, _event: tk.Event) -> None:
        self._release_job = self.root.after(_KEY_REPEAT_MS, self._space_released)

    def _space_released(self) -> None:
        self._release_job = None
        self.hide_predictions = False
        self.render()

    # --- state -> screen

    def render(self) -> None:
        if self.scan is not None:  # the scan shows its progress until it is done
            return
        s = self.session
        index, total = s.position
        if s.tiles_pending:  # seconds on a large image: say so before the window stops answering
            self.status.config(text=f"{index} / {total}    {s.image_name}    running the model on tiles…", fg="black")
            self.root.update_idletasks()
        predictions = s.predictions  # runs the model the first time an image is shown (and its tiles)
        from_tiles = {id(p) for p in s.tile_predictions}
        parts = [f"{index} / {total}", s.image_name, f"threshold {s.threshold:.2f}",
                 f"{len(predictions)} Prediction{'' if len(predictions) == 1 else 's'}"]
        if s.tiled:
            parts.append(f"tiles on: {len(from_tiles)} from tiles")
        if s.manual_status is not None:
            parts.append(f"[{s.manual_status.value}]")
        if s.only_mistakes:
            parts.append(self._mistake_text())
        if s.is_marked:
            parts.append("MARKED")
        if s.error:
            parts.append(s.error)
        if s.notice:
            parts.append(s.notice)
        self.status.config(text="    ".join(parts), fg="#c03030" if s.error else "black")
        if self.threshold.get() != s.threshold:  # moved by a key: move the slider along
            self.threshold.set(s.threshold)
        self.mark_button.config(text="Unmark (M)" if s.is_marked else "Mark (M)")
        if self.manual_button is not None:
            verb = "Hide" if s.show_manual else "Show"
            self.manual_button.config(text=f"{verb} manual bounding boxes (B)")
        if self.mistakes_button is not None:
            self.mistakes_button.config(text=f"Only Mistakes: {'on' if s.only_mistakes else 'off'} (W)")
        if self.tiles_button is not None:
            self.tiles_button.config(text=f"Tiles: {'on' if s.tiled else 'off'} (T)")

        self.canvas.delete("all")
        image = s.image
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if image is None or cw < 2 or ch < 2:
            return
        view = Viewport.fit(image.size, (cw, ch))
        left, top, width, height = view.image_rect
        size = (max(1, round(width)), max(1, round(height)))
        key = (s.image_name, size)
        if key != self._shown_key:  # resizing a full-size photo is slow; only when needed
            self.photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.LANCZOS))
            self._shown_key = key
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")

        for box in s.manual_boxes:
            self._draw(view, box, box.label, dash=_MANUAL_DASH, tag_below=True)
        if not self.hide_predictions:
            for prediction in reversed(predictions):  # best drawn last, on top
                box = prediction.box
                mark = " ▪" if id(prediction) in from_tiles else ""
                self._draw(view, box, f"{box.label} {prediction.confidence:.2f}{mark}")
        if s.in_test_reserve:
            self._badge(view, "TEST RESERVE")

    def _mistake_text(self) -> str:
        s = self.session
        d = s.disagreement
        if d is None:
            return "not judged"
        if not d.is_mistake:
            return f"not a Mistake at {s.threshold:.2f}"
        return f"{d.missed} missed · {d.extra} extra"

    def _badge(self, view: Viewport, text: str) -> None:
        left, top, _, _ = view.image_rect
        item = self.canvas.create_text(
            left + 8, top + 6, text=text, anchor="nw", fill="black", font=("TkDefaultFont", 11, "bold"),
        )
        x0, y0, x1, y1 = self.canvas.bbox(item)
        self.canvas.create_rectangle(x0 - 5, y0 - 3, x1 + 5, y1 + 3, fill=_RESERVE_BADGE, outline=_RESERVE_BADGE)
        self.canvas.tag_raise(item)

    def _draw(self, view: Viewport, box: Box, text: str, dash=None, tag_below=False) -> None:
        color = self.colors.get(box.label, "white")
        x0, y0, x1, y1 = view.box_on_canvas(box)
        self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2, dash=dash)
        _, top, _, height = view.image_rect
        if tag_below:
            tag_y = y1 if y1 + 16 <= top + height else y1 - 16
        else:
            tag_y = y0 - 16 if y0 - 16 >= top else y0
        item = self.canvas.create_text(
            x0 + 3, tag_y + 1, text=text, anchor="nw", fill="black",
            font=("TkDefaultFont", 9, "italic" if tag_below else "bold"),
        )
        self.canvas.create_rectangle(self.canvas.bbox(item), fill=color, outline=color)
        self.canvas.tag_raise(item)


def run_inspection_window(session: InspectionSession, labels: list[str]) -> None:
    root = tk.Tk()
    InspectionWindow(root, session, labels)
    root.mainloop()
