"""Tkinter window for Inspection (ADR 0001).

Deliberately thin: it draws state and forwards events to InspectionSession,
which holds all behaviour and is what the tests cover.
"""

from __future__ import annotations

import tkinter as tk

from PIL import Image, ImageTk

from jdas.inspection import MAX_THRESHOLD, MIN_THRESHOLD, InspectionSession
from jdas.pool import Box
from jdas.annotate_ui import CANVAS_BG, PALETTE
from jdas.viewport import Viewport

# X11 repeats a held key as press/release pairs; a release only counts if no
# press follows within this many milliseconds.
_KEY_REPEAT_MS = 80
_MANUAL_DASH = (6, 4)


class InspectionWindow:
    def __init__(self, root: tk.Tk, session: InspectionSession, labels: list[str]):
        self.root = root
        self.session = session
        self.colors = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}
        self.photo: ImageTk.PhotoImage | None = None
        self._shown_key: tuple | None = None
        self.hide_predictions = False
        self._release_job: str | None = None

        root.title("jdas inspect")
        root.geometry("1100x800")

        self.status = tk.Label(root, anchor="w", font=("TkDefaultFont", 11, "bold"))
        self.status.pack(fill="x", padx=8, pady=(6, 2))

        self.canvas = tk.Canvas(root, bg=CANVAS_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)

        actions = tk.Frame(root)
        actions.pack(fill="x", padx=8, pady=(2, 8))
        tk.Button(actions, text="◀ Previous (←)", command=self._do(session.previous)).pack(side="left")
        tk.Button(actions, text="Next (→) ▶", command=self._do(session.next)).pack(side="left", padx=4)
        tk.Label(actions, text="Threshold (− / +)").pack(side="left", padx=(16, 4), anchor="s")
        self.threshold = tk.DoubleVar(value=session.threshold)
        tk.Scale(
            actions, variable=self.threshold, command=self.on_slider, orient="horizontal",
            from_=MIN_THRESHOLD, to=MAX_THRESHOLD, resolution=0.01, length=260,
            takefocus=0,  # with focus, a Scale would take the arrow keys meant for browsing
        ).pack(side="left")
        tk.Button(actions, text="Close (Esc)", command=root.destroy).pack(side="right")
        self.mark_button = tk.Button(actions, command=self._do(session.toggle_mark))
        self.mark_button.pack(side="right", padx=4)
        self.manual_button = None
        if session.has_manual:
            self.manual_button = tk.Button(actions, command=self._do(session.toggle_manual))
            self.manual_button.pack(side="right", padx=4)

        hint = "Hold Space to hide Predictions"
        if session.has_manual:
            hint += "    ·    Manual Boxes are dashed, with the Label in italics below"
        tk.Label(root, text=hint, fg="gray", anchor="w").pack(fill="x", padx=8, pady=(0, 6))

        self.canvas.bind("<Configure>", lambda _e: self.render())
        for key, action in [
            ("<Right>", session.next),
            ("<Left>", session.previous),
            ("<plus>", session.raise_threshold),
            ("<equal>", session.raise_threshold),
            ("<KP_Add>", session.raise_threshold),
            ("<minus>", session.lower_threshold),
            ("<KP_Subtract>", session.lower_threshold),
            ("<KeyPress-b>", session.toggle_manual),
            ("<KeyPress-m>", session.toggle_mark),
        ]:
            root.bind(key, lambda _e, action=action: self._do(action)())
        root.bind("<KeyPress-space>", self.on_space_press)
        root.bind("<KeyRelease-space>", self.on_space_release)
        root.bind("<Escape>", lambda _e: root.destroy())

    def _do(self, action):
        def run():
            action()
            self.render()

        return run

    def on_slider(self, value: str) -> None:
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
        s = self.session
        index, total = s.position
        predictions = s.predictions  # runs the model the first time an image is shown
        parts = [f"{index} / {total}", s.image_name, f"threshold {s.threshold:.2f}",
                 f"{len(predictions)} Prediction{'' if len(predictions) == 1 else 's'}"]
        if s.manual_status is not None:
            parts.append(f"[{s.manual_status.value}]")
        if s.is_marked:
            parts.append("MARKED")
        if s.error:
            parts.append(s.error)
        self.status.config(text="    ".join(parts), fg="#c03030" if s.error else "black")
        if self.threshold.get() != s.threshold:  # moved by a key: move the slider along
            self.threshold.set(s.threshold)
        self.mark_button.config(text="Unmark (M)" if s.is_marked else "Mark (M)")
        if self.manual_button is not None:
            verb = "Hide" if s.show_manual else "Show"
            self.manual_button.config(text=f"{verb} manual bounding boxes (B)")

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
            self.photo = ImageTk.PhotoImage(image.resize(size, Image.LANCZOS))
            self._shown_key = key
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")

        for box in s.manual_boxes:
            self._draw(view, box, box.label, dash=_MANUAL_DASH, tag_below=True)
        if not self.hide_predictions:
            for prediction in reversed(predictions):  # best drawn last, on top
                box = prediction.box
                self._draw(view, box, f"{box.label} {prediction.confidence:.2f}")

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
