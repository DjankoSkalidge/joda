"""Tkinter window for the annotation tool (ADR 0001).

Deliberately thin: it draws state and forwards events to AnnotationSession,
which holds all behaviour and is what the tests cover.
"""

from __future__ import annotations

import tkinter as tk
from functools import partial
from tkinter import messagebox

from PIL import Image, ImageTk

from jdas.annotation import AnnotationSession
from jdas.palette import CANVAS_BG, PALETTE
from jdas.viewport import Viewport



class AnnotationWindow:
    def __init__(self, root: tk.Tk, session: AnnotationSession):
        self.root = root
        self.session = session
        self.colors = {
            label: PALETTE[i % len(PALETTE)] for i, label in enumerate(session.pool.labels)
        }
        self.image: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.view: Viewport | None = None
        self.drag_start: tuple[float, float] | None = None
        self.rubber_band: int | None = None

        root.title("jdas annotate")
        root.geometry("1100x800")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.main = tk.Frame(root)
        self.main.pack(fill="both", expand=True)

        self.status = tk.Label(self.main, anchor="w", font=("TkDefaultFont", 11, "bold"))
        self.status.pack(fill="x", padx=8, pady=(6, 2))

        labels_bar = tk.Frame(self.main)
        labels_bar.pack(fill="x", padx=8, pady=2)
        self.label_buttons: dict[str, tk.Button] = {}
        for i, label in enumerate(session.pool.labels, start=1):
            if label not in session.checking:
                continue  # a session for some Labels only: the others keep their numbers and colours (ADR 0034)
            text = f"{i}  {label}" if i <= 9 else label
            button = tk.Button(
                labels_bar,
                text=text,
                bg=self.colors[label],
                activebackground=self.colors[label],
                command=partial(self.select_label, label),
            )
            button.pack(side="left", padx=2)
            self.label_buttons[label] = button

        self.canvas = tk.Canvas(self.main, bg=CANVAS_BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)

        actions = tk.Frame(self.main)
        actions.pack(fill="x", padx=8, pady=(2, 8))
        self.previous_button = tk.Button(actions, text="Previous (←)", command=self.previous)
        self.previous_button.pack(side="left", padx=(0, 4))
        tk.Button(actions, text="Undo (Ctrl+Z)", command=self.undo).pack(side="left")
        hint = "Right-click a box to delete it"
        if session.suggesting_from:
            hint += "; Suggestions (?) are saved unless deleted"
        tk.Label(actions, text=hint, fg="gray").pack(side="left", padx=12)
        self.save_button = tk.Button(actions, text="Save & Next (Enter / Space)", command=self.save_next)
        self.save_button.pack(side="right")
        tk.Button(actions, text="Skip (S)", command=self.skip).pack(side="right", padx=4)
        tk.Button(actions, text="Discard (D)", command=self.discard).pack(side="right", padx=4)

        self.canvas.bind("<Configure>", lambda _e: self.render())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<ButtonPress-3>", self.on_right_click)
        root.bind("<Return>", lambda _e: self.save_next())
        root.bind("<KeyPress-space>", lambda _e: self.save_next())
        root.bind("<KeyPress-s>", lambda _e: self.skip())
        root.bind("<KeyPress-d>", lambda _e: self.discard())
        root.bind("<Control-z>", lambda _e: self.undo())
        root.bind("<Left>", lambda _e: self.previous())
        for n in range(1, 10):
            root.bind(f"<KeyPress-{n}>", partial(self._on_number, n))

        self.load_image()

    # --- state -> screen -------------------------------------------------

    def load_image(self) -> None:
        if self.session.done:
            self.show_summary()
            return
        self.image = self.session.image
        # An unreadable image can only be Skipped or Discarded.
        self.save_button.config(state="disabled" if self.session.error else "normal")
        self.previous_button.config(state="normal" if self.session.can_go_back else "disabled")
        self.render()

    def render(self) -> None:
        if self.session.done:
            return
        index, total = self.session.position
        status = f"{index} / {total}    {self.session.image_name}"
        if self.session.only:
            status += f"    checking: {', '.join(self.session.checking)}"
        elif self.session.still_to_check:
            status += f"    check: {', '.join(self.session.still_to_check)}"
        if self.session.suggesting_from:
            status += f"    suggestions: {self.session.suggesting_from}"
        self.status.config(text=status)
        for label, button in self.label_buttons.items():
            selected = label == self.session.label
            button.config(relief="sunken" if selected else "raised", bd=4 if selected else 1)

        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        if self.image is None:
            self.view = None  # nothing to draw Boxes on
            self.canvas.delete("all")
            self.canvas.create_text(
                cw / 2, ch / 2, width=cw - 40, fill="white", font=("TkDefaultFont", 12),
                text=f"{self.session.error}\n\nSkip (S) to leave it for later, or Discard (D) to never use it.",
            )
            return
        self.view = Viewport.fit(self.image.size, (cw, ch))
        left, top, width, height = self.view.image_rect
        shown = self.image.resize((max(1, round(width)), max(1, round(height))), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")
        for box in self.session.locked:
            self.draw_box(box, top, locked=True)
        for box in self.session.boxes:
            self.draw_box(box, top, locked=False, suggested=self.session.is_suggestion(box))

    def _on_number(self, n: int, _event: tk.Event) -> None:
        self.select_label_number(n)

    def draw_box(self, box, top: float, locked: bool, suggested: bool = False) -> None:
        """A Box with its Label above it; a locked one (a Label not being checked) dashed, its tag unfilled.

        A Suggestion (ADR 0045) is dotted, its tag filled and marked with a ?: it is saved unless deleted.
        """
        assert self.view is not None, "Boxes are drawn once an image is shown"
        color = self.colors.get(box.label, "white")
        x0, y0, x1, y1 = self.view.box_on_canvas(box)
        dash = (6, 4) if locked else (2, 3) if suggested else ()
        self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2, dash=dash)
        tag_y = y0 - 16 if y0 - 16 >= top else y0
        text = self.canvas.create_text(
            x0 + 3, tag_y + 1, text=f"{box.label} ?" if suggested else box.label, anchor="nw",
            fill=color if locked else "black", font=("TkDefaultFont", 9, "bold"),
        )
        if not locked:
            self.canvas.create_rectangle(self.canvas.bbox(text), fill=color, outline=color)
            self.canvas.tag_raise(text)

    def show_summary(self) -> None:
        s = self.session.summary
        self.main.destroy()
        frame = tk.Frame(self.root, padx=40, pady=40)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, text="All done", font=("TkDefaultFont", 18, "bold")).pack(pady=(0, 16))
        for name, count in [
            ("Annotated", s.annotated),
            ("Background images", s.background),
            ("Discarded", s.discarded),
            ("Skipped", s.skipped),
        ]:
            tk.Label(frame, text=f"{name}: {count}", font=("TkDefaultFont", 12)).pack(anchor="center")
        if self.session.suggesting_from:
            tk.Label(frame, text=f"Suggestions kept: {s.kept} of {s.suggested}",
                     font=("TkDefaultFont", 12)).pack(anchor="center")
        tk.Button(frame, text="Close", command=self.root.destroy, width=12).pack(pady=(20, 0))
        keys = ["<Return>", "<KeyPress-space>", "<KeyPress-s>", "<KeyPress-d>", "<Control-z>", "<Left>"]
        for key in keys + [f"<KeyPress-{n}>" for n in range(1, 10)]:
            self.root.unbind(key)
        self.root.bind("<Return>", lambda _e: self.root.destroy())

    # --- screen -> session -------------------------------------------------

    def select_label(self, label: str) -> None:
        self.session.select_label(label)
        self.render()

    def select_label_number(self, n: int) -> None:
        self.session.select_label_number(n)
        self.render()

    def on_press(self, event: tk.Event) -> None:
        self.drag_start = (event.x, event.y)

    def on_drag(self, event: tk.Event) -> None:
        if self.drag_start is None:
            return
        if self.rubber_band is not None:
            self.canvas.delete(self.rubber_band)
        self.rubber_band = self.canvas.create_rectangle(
            *self.drag_start, event.x, event.y,
            outline=self.colors[self.session.label], width=2, dash=(4, 2),
        )

    def on_release(self, event: tk.Event) -> None:
        if self.rubber_band is not None:
            self.canvas.delete(self.rubber_band)
            self.rubber_band = None
        start, self.drag_start = self.drag_start, None
        if start is None or self.view is None:
            return
        corners = self.view.drag_to_corners(start, (event.x, event.y))
        if corners is not None:
            self.session.add_box(*corners)
            self.render()

    def on_right_click(self, event: tk.Event) -> None:
        if self.view is None:
            return
        left, top, width, height = self.view.image_rect
        inside = left <= event.x <= left + width and top <= event.y <= top + height
        if inside and self.session.delete_at(*self.view.to_normalized(event.x, event.y)):
            self.render()

    def undo(self) -> None:
        self.session.undo()
        self.render()

    def save_next(self) -> None:
        if self.session.error:
            self.root.bell()
            return
        self._act(self.session.save_next)

    def skip(self) -> None:
        self._act(self.session.skip)

    def discard(self) -> None:
        self._act(self.session.discard)

    def previous(self) -> None:
        if self.session.done or not self.session.can_go_back:
            return
        if self.session.has_unsaved_changes and not messagebox.askyesno(
            "jdas", "This image has unsaved boxes. Go back anyway and lose them?"
        ):
            return
        self.session.previous()
        self.load_image()

    def _act(self, action) -> None:
        if self.session.done:
            return
        try:
            action()
        except OSError as e:
            messagebox.showerror("jdas", f"Could not write {self.session.image_name}:\n{e}")
            return
        self.load_image()

    def on_close(self) -> None:
        if (
            not self.session.done
            and self.session.has_unsaved_changes
            and not messagebox.askyesno(
                "jdas", "This image has unsaved boxes. Close anyway and lose them?"
            )
        ):
            return
        self.root.destroy()


def run_annotation_window(session: AnnotationSession) -> None:
    root = tk.Tk()
    AnnotationWindow(root, session)
    root.mainloop()
