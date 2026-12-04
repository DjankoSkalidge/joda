"""Tkinter window for Sort Boxes: one Attribute on a Label's Boxes (ADR 0050, as ADR 0001 for annotate).

Deliberately thin, as the annotate window is: it draws the SortSession's state and forwards
the buttons and keys to it, which holds all behaviour and is what the tests cover. It shows what
the sorting page shows: the whole image with the Box, a crop around it, and a button per Choice.
"""

from __future__ import annotations

import tkinter as tk
from functools import partial
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageTk

from jdas.annotation import read_upright
from jdas.box import Box
from jdas.sorting import SortSession, crop_around
from jdas.palette import CANVAS_BG, label_color

Region = tuple[float, float, float, float]  # left, top, width, height, normalised to the image
WHOLE: Region = (0.0, 0.0, 1.0, 1.0)


class SortWindow:
    def __init__(self, root: tk.Tk, session: SortSession):
        self.root = root
        self.session = session
        self.colors = {label: label_color(i) for i, label in enumerate(session.labels)}
        self.photos: list[ImageTk.PhotoImage] = []  # Tk shows a PhotoImage only while it is referenced
        self._read: dict[Path, tuple[Image.Image | None, str | None]] = {}

        root.title(f"jdas sort-boxes: {session.label} {session.attribute.name}")
        root.geometry("1200x800")
        root.protocol("WM_DELETE_WINDOW", root.destroy)  # every decision is saved already
        self._build()

    def _build(self) -> None:
        """The sorting screen; built again when Back leaves the summary."""
        root, session = self.root, self.session
        self.main = tk.Frame(root)
        self.main.pack(fill="both", expand=True)
        self.status = tk.Label(self.main, anchor="w", font=("TkDefaultFont", 11, "bold"))
        self.status.pack(fill="x", padx=8, pady=(6, 2))

        views = tk.Frame(self.main)
        views.pack(fill="both", expand=True, padx=8, pady=4)
        views.columnconfigure(0, weight=1, uniform="view")
        views.columnconfigure(1, weight=1, uniform="view")
        views.rowconfigure(0, weight=1)
        self.whole = tk.Canvas(views, bg=CANVAS_BG, highlightthickness=0)
        self.crop = tk.Canvas(views, bg=CANVAS_BG, highlightthickness=0)
        self.whole.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.crop.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        options = tk.Frame(self.main)
        options.pack(fill="x", padx=8, pady=4)
        self.option_buttons: list[tk.Button] = []
        color = self.colors[session.label]
        for number, _choice in enumerate(session.options, start=1):
            options.columnconfigure(number - 1, weight=1, uniform="option")
            button = tk.Button(options, font=("TkDefaultFont", 13, "bold"), height=2, bg=color,
                               activebackground=color, command=partial(self.sort, number))
            button.grid(row=0, column=number - 1, sticky="ew", padx=2)
            self.option_buttons.append(button)

        actions = tk.Frame(self.main)
        actions.pack(fill="x", padx=8, pady=(2, 8))
        self.back_button = tk.Button(actions, text="Back (←)", command=self.back)
        self.back_button.pack(side="left", padx=(0, 4))
        tk.Button(actions, text="Skip (S)", command=self.skip).pack(side="left", padx=4)
        tk.Button(actions, text="Delete Box (D)", command=self.delete).pack(side="left", padx=4)
        keys = f"1–{len(session.options)}: give the Box that {session.attribute.name}; every decision is saved at once"
        tk.Label(actions, text=keys, fg="gray").pack(side="left", padx=12)
        tk.Button(actions, text="Close", command=root.destroy).pack(side="right")

        root.unbind("<Return>")
        for canvas in (self.whole, self.crop):
            canvas.bind("<Configure>", lambda _e: self.render())
        for number in range(1, len(session.options) + 1):
            root.bind(f"<KeyPress-{number}>", partial(self._on_number, number))
        root.bind("<KeyPress-s>", lambda _e: self.skip())
        root.bind("<KeyPress-d>", lambda _e: self.delete())
        root.bind("<Delete>", lambda _e: self.delete())
        root.bind("<Left>", lambda _e: self.back())
        root.bind("<BackSpace>", lambda _e: self.back())
        self.show()

    # --- state -> screen -------------------------------------------------

    def show(self) -> None:
        if self.session.done:
            self.show_summary()
            return
        self.back_button.config(state="normal" if self.session.can_go_back else "disabled")
        summary = self.session.summary
        for number, (choice, button) in enumerate(zip(self.session.options, self.option_buttons, strict=True), start=1):
            button.config(text=f"{number}  {choice}  ({summary.sorted[choice]})")
        self.render()

    def render(self) -> None:
        if self.session.done:
            return
        index, total = self.session.position
        session = self.session
        box = session.box
        assert box is not None
        others = [f"{name}: {choice}" for name, choice in box.attributes]
        self.status.config(text=f"{session.label}: {session.attribute.name}?    Box {index} / {total}    "
                                f"{session.image_name}    {session.boxes_left} without {session.attribute.name} left"
                                + (f"    ({', '.join(others)})" if others else ""))
        assert box is not None and self.session.image_name is not None
        image, error = self._image(self.session.pool.folder / self.session.image_name)
        self.photos = []
        self._draw(self.whole, image, error, WHOLE, box, self.session.others)
        self._draw(self.crop, image, error, crop_around(box), box, self.session.others)
        if (next_name := self.session.next_image_name) is not None:
            self.root.after_idle(lambda: self._image(self.session.pool.folder / next_name))  # read ahead

    def _image(self, path: Path) -> tuple[Image.Image | None, str | None]:
        """The image upright, read once; only this Box's and the next one's are kept."""
        if path not in self._read:
            self._read[path] = read_upright(path)
            keep = {self.session.image_name, self.session.next_image_name}
            for old in [p for p in self._read if p.name not in keep and p != path]:
                del self._read[old]
        return self._read[path]

    def _draw(self, canvas: tk.Canvas, image: Image.Image | None, error: str | None, region: Region, box: Box,
              others: list[Box]) -> None:
        """`region` of the image, fitted to the canvas, with the Box thick and the image's other Boxes dashed."""
        canvas.delete("all")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        if image is None:
            canvas.create_text(cw / 2, ch / 2, width=cw - 40, fill="white", font=("TkDefaultFont", 12),
                               text=f"{error}\n\nThe Box can still be sorted, skipped or deleted.")
            return
        x, y, w, h = region
        iw, ih = image.size
        part = image.crop((round(x * iw), round(y * ih), round((x + w) * iw), round((y + h) * ih)))
        scale = min(cw / part.width, ch / part.height)
        width, height = max(1, round(part.width * scale)), max(1, round(part.height * scale))
        left, top = (cw - width) / 2, (ch - height) / 2
        photo = ImageTk.PhotoImage(part.resize((width, height), Image.Resampling.LANCZOS))
        self.photos.append(photo)
        canvas.create_image(left, top, image=photo, anchor="nw")

        def corners(b: Box) -> tuple[float, float, float, float]:
            return (left + (b.cx - b.w / 2 - x) / w * width, top + (b.cy - b.h / 2 - y) / h * height,
                    left + (b.cx + b.w / 2 - x) / w * width, top + (b.cy + b.h / 2 - y) / h * height)

        for other in others:
            canvas.create_rectangle(*corners(other), outline=self.colors.get(other.label, "white"), width=1,
                                    dash=(5, 4))
        canvas.create_rectangle(*corners(box), outline="black", width=6)  # a dark ring: it shows on a light image
        canvas.create_rectangle(*corners(box), outline=self.colors[box.label], width=3)

    def show_summary(self) -> None:
        s = self.session.summary
        session = self.session
        self.main.destroy()
        frame = tk.Frame(self.root, padx=40, pady=40)
        frame.pack(fill="both", expand=True)
        for number in range(1, len(self.session.options) + 1):
            self.root.unbind(f"<KeyPress-{number}>")
        for key in ("<KeyPress-s>", "<KeyPress-d>", "<Delete>"):
            self.root.unbind(key)
        left = session.boxes_left
        tk.Label(frame, text="All done", font=("TkDefaultFont", 18, "bold")).pack(pady=(0, 8))
        text = (f"Every {session.label} Box has its {session.attribute.name} now." if not left
                else f"Every Box of this session has been dealt with; {left} {session.label} Boxes without "
                     f"{session.attribute.name} left, skipped ones included.")
        tk.Label(frame, text=text, font=("TkDefaultFont", 12)).pack(pady=(0, 16))
        for choice in session.options:
            tk.Label(frame, text=f"{choice}: {s.sorted[choice]}", font=("TkDefaultFont", 12)).pack()
        tk.Label(frame, text=f"Deleted: {s.deleted}", font=("TkDefaultFont", 12)).pack()
        tk.Label(frame, text=f"Skipped: {s.skipped}", font=("TkDefaultFont", 12)).pack()
        buttons = tk.Frame(frame)
        buttons.pack(pady=(20, 0))
        if self.session.can_go_back:
            tk.Button(buttons, text="Back (←)", command=self.back, width=12).pack(side="left", padx=4)
        tk.Button(buttons, text="Close", command=self.root.destroy, width=12).pack(side="left", padx=4)
        self.root.bind("<Return>", lambda _e: self.root.destroy())

    # --- screen -> session -------------------------------------------------

    def _on_number(self, option: int, _event: tk.Event) -> None:
        self.sort(option)

    def sort(self, option: int) -> None:
        self._act(lambda: self.session.sort(option))

    def skip(self) -> None:
        self._act(self.session.skip)

    def delete(self) -> None:
        self._act(self.session.delete)

    def back(self) -> None:
        if not self.session.can_go_back:
            return
        if not self.session.done:
            self._act(self.session.back)
            return
        # From the summary: the sorting screen comes back, at the last Box.
        self.session.back()
        for child in self.root.winfo_children():
            child.destroy()
        self._build()

    def _act(self, action) -> None:
        if self.session.done:
            return
        try:
            action()
        except OSError as e:
            messagebox.showerror("jdas", f"Could not write the Pool:\n{e}")
            return
        self.show()


def run_sort_window(session: SortSession) -> None:
    root = tk.Tk()
    SortWindow(root, session)
    root.mainloop()
