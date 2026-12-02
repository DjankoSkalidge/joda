"""What a training tool does for jdas: the Trainer interface, and what Trainers share (ADR 0007, 0031).

A Trainer trains, predicts and exports, each in processes of its own (`run_process`), so PyTorch
never becomes a jdas dependency. Pretrained weights named by a bare model name are kept in one
Weights cache per machine, shared by every Project (ADR 0018).
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

from jdas.detector import Prediction
from jdas.errors import JdasError
from jdas.training_run import Family


@dataclass(frozen=True)
class Predicted:
    """What a Trainer's model found on a Split's images."""

    version: str  # of the training tool
    predictions: dict[str, list[Prediction]]  # image path → Predictions, down to MIN_CONFIDENCE


class StopWithoutTesting(KeyboardInterrupt):
    """SIGTERM: stop training, keep the weights, and skip testing and exporting (ADR 0013)."""


@dataclass(frozen=True)
class Attach:
    """How the trainer's processes hang on to this one."""

    output: IO[str] | None = None  # where their output goes; None for the terminal
    pass_fds: tuple[int, ...] = ()  # kept open in them: the run's lock lasts until they end


class Trainer(Protocol):
    """The program that does the work: one per training tool (see `jdas.trainers`), or a fake in the tests."""

    def has_gpu(self) -> bool: ...

    def download(self, name: str, folder: Path, attach: Attach = Attach()) -> Path:
        """Download the pretrained weights `name` into `folder`; returns where they ended up."""
        ...

    def train(self, model: str, data: Path, run_dir: Path, device: str, family: Family, settings: dict,
              attach: Attach = Attach()) -> int:
        """Train with `settings` (a family's settings); returns the exit code.

        Raises KeyboardInterrupt on Ctrl+C, StopWithoutTesting on SIGTERM.
        """
        ...

    def predict(self, weights: Path, images: list[Path], labels: list[str], family: Family, imgsz: int,
                device: str, cwd: Path, attach: Attach = Attach()) -> Predicted:
        """What `weights` finds on `images` at `imgsz`, the size it trained at, down to MIN_CONFIDENCE.

        `labels` are the run's, by class ID. jdas scores the Predictions itself (`evaluate`, ADR 0032).
        """
        ...

    def export(self, weights: Path, family: Family, imgsz: int, attach: Attach = Attach()) -> dict:
        """Export `weights` to ONNX with an input of `imgsz` × `imgsz`."""
        ...


def weights_cache() -> Path:
    """The Weights cache: pretrained weights by name, shared by every Project on this machine (ADR 0018).

    `$JDAS_CACHE/weights`, else `$XDG_CACHE_HOME/jdas/weights`, else `~/.cache/jdas/weights`.
    """
    if root := os.environ.get("JDAS_CACHE"):
        return Path(root).expanduser() / "weights"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".cache"
    return base / "jdas" / "weights"


def pretrained_weights(model: str, trainer: Trainer, say: Callable[[str], None], attach: Attach = Attach()) -> Path:
    """The weights file a run starts from: `model` itself when it is a file, else from the Weights cache.

    A name not in the cache yet is downloaded into a temporary folder inside it and
    then renamed into place, so the cache never holds a half-downloaded file, and two
    runs downloading the same name at once both end with a whole one.
    """
    if Path(model).is_absolute():
        return Path(model)
    cache = weights_cache()
    cached = cache / model
    if cached.is_file():
        say(f"Using {model} from the Weights cache, {cache}")
        return cached
    cache.mkdir(parents=True, exist_ok=True)
    say(f"Downloading {model} into the Weights cache, {cache} ...")
    failed = f"could not download {model}; is it a model name its training tool knows? (see the output above)"
    with tempfile.TemporaryDirectory(dir=cache, prefix=".download-") as tmp:
        try:
            got = trainer.download(model, Path(tmp), attach=attach)
        except JdasError as e:
            raise JdasError(failed) from e
        except KeyboardInterrupt:
            raise JdasError(f"stopped while downloading {model}; there is no model") from None
        if not got.is_file():
            raise JdasError(failed)
        if got.parent != Path(tmp):  # Ultralytics found it elsewhere (its own weights_dir): copy it in
            got = Path(shutil.copy2(got, Path(tmp) / model))
        os.replace(got, cached)
    return cached


def nvidia_gpu() -> bool:
    """Whether this machine has an NVIDIA GPU that nvidia-smi can see."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return listed.returncode == 0 and "GPU 0" in listed.stdout


def run_process(command: list[str], cwd: Path, attach: Attach = Attach()) -> int:
    """Run a command and return its exit code.

    On Ctrl+C, wait for it to stop, then re-raise. On SIGTERM, pass it Ctrl+C
    (SIGINT, which uvx hands on to Ultralytics), wait the same way, and raise
    StopWithoutTesting.
    """
    try:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=attach.output,
            stderr=None if attach.output is None else subprocess.STDOUT, pass_fds=attach.pass_fds,
        )
    except FileNotFoundError as e:
        raise JdasError("jdas train needs uv (uvx); see https://docs.astral.sh/uv/") from e
    with _sigterm_stops(process):
        try:
            return process.wait()
        except KeyboardInterrupt as stop:  # noqa: F841  raised below; ruff loses it past the nested except
            # Ctrl+C reached Ultralytics too; let it save its weights and finish.
            while True:
                try:
                    process.wait()
                    break
                except KeyboardInterrupt as again:
                    if isinstance(again, StopWithoutTesting):
                        stop = again  # asked to skip testing as well
            raise stop


@contextmanager
def _sigterm_stops(process: subprocess.Popen) -> Iterator[None]:
    """While `process` runs, SIGTERM stops it as Ctrl+C would and raises StopWithoutTesting."""
    if threading.current_thread() is not threading.main_thread():
        yield  # signal handlers can only be set from the main thread
        return

    def stop(signum, frame):
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        raise StopWithoutTesting

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
