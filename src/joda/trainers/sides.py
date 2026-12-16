"""Running a Trainer's side program: the half of it that runs in its tool's own environment (ADR 0031).

Every side program (`ultralytics_side.py`, `rfdetr_side.py`) is started the same way,

    <the tool's python> -I <side>.py ARGS.json

with its arguments as JSON in a file, and every action but `train` writes its result as
JSON to the file ARGS names as `out`. `-I` keeps the side program's own folder (this one)
off its import path, where `ultralytics.py` and `rfdetr.py` would hide the packages of
those names, and ignores PYTHONPATH.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from joda.box import Box
from joda.detector import Prediction
from joda.errors import JodaError
from joda.trainers.base import Attach, Predicted, run_process

# Starts every tool's environment. uvx takes the newest Python it finds, and reads no `.python-version`:
# a Python just released breaks training, as onnxruntime has no build for it yet (3.15, December 2026).
UVX = ["uvx", "--python", "3.12"]


def run_side(python: list[str], side: Path, args: dict, cwd: Path, attach: Attach) -> int:
    """Run `side` with `python` (a command that starts its tool's Python); returns its exit code."""
    with tempfile.TemporaryDirectory() as tmp:
        arguments = Path(tmp) / "args.json"
        arguments.write_text(json.dumps(args))
        return run_process([*python, "-I", str(side), str(arguments)], cwd=cwd, attach=attach)


def side_result(python: list[str], side: Path, args: dict, cwd: Path, attach: Attach, tool: str) -> dict:
    """Run `side` for an action with a result, and read it."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        code = run_side(python, side, {**args, "out": str(out)}, cwd, attach)
        if code != 0 or not out.is_file():
            raise JodaError(f"{tool} failed (exit code {code}); see its output above")
        return json.loads(out.read_text())


def predicted(result: dict) -> Predicted:
    """A `predict` action's result: rows of [label, cx, cy, w, h, confidence] per image."""
    return Predicted(result["version"], {
        image: [Prediction(Box(label, cx, cy, w, h), confidence) for label, cx, cy, w, h, confidence in rows]
        for image, rows in result["predictions"].items()
    })
