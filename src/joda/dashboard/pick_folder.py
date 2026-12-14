"""The system's folder dialog, for the Dashboard (ADR 0015): prints the chosen folder, or nothing when cancelled.

    python -m joda.dashboard.pick_folder [--title TEXT] [--start FOLDER]

It runs as a process of its own, because Tkinter must own the main thread, and
the server's is uvicorn's.
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m joda.dashboard.pick_folder")
    parser.add_argument("--title", default="Choose a folder")
    parser.add_argument("--start", default=str(Path.home()))
    args = parser.parse_args()

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # over the browser that asked for it
    folder = filedialog.askdirectory(parent=root, title=args.title, initialdir=args.start, mustexist=True)
    root.destroy()
    if folder:
        print(Path(folder).resolve())


if __name__ == "__main__":
    main()
