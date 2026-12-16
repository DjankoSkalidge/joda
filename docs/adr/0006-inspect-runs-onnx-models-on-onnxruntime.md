# Inspect runs ONNX models on ONNX Runtime, as an optional extra

Partly superseded by ADR 0056: ONNX Runtime is a normal dependency, and there is no `inspect` extra.

`joda inspect` takes the model as an Ultralytics ONNX export and runs it with ONNX Runtime (`onnxruntime`), installed only through the `inspect` extra (`uv sync --extra inspect`, `pip install 'joda[inspect]'`). The ONNX file is what a model runs as outside joda, so an Inspection shows exactly the model that will run there. ONNX Runtime is a few tens of MB with an MIT licence; the rest of joda keeps working without it, as `add-to-pool` does without ffmpeg.

The code that runs the model and reads its output (`joda/detector.py`) is copied from the media-server tool that already ran these models, as `joda/media.py` was copied from it before. It reads the standard output layout (YOLO11 and YOLO26, as exported by Ultralytics 8.4), the duplicate-free one (`nms=True` exports) and RT-DETR's, which has the same shape as the duplicate-free one but other columns and is recognised by the model's description.

## Considered Options

- **Ultralytics with the `.pt` file**: no export step, but brings PyTorch (several GB) and an AGPL licence into joda, which ADR 0001's light-install goal rules out.
- **Depend on the media-server tool**: one copy of the code, but ties joda to that tool and all of its dependencies (insightface, CUDA).
- **ONNX Runtime as a required dependency**: simpler install instructions, but every user pays for a feature only model trainers need.

## Consequences

- Two copies of the YOLO output parsing exist; a fix in one should be made in the other.
- The `inspect` extra installs the CPU build of ONNX Runtime. If `onnxruntime-gpu` is installed instead, Inspection uses the GPU without code changes. On the CPU a model takes roughly 0.1–0.3 s per image, fine for browsing.
- `uv sync` without `--extra inspect` removes ONNX Runtime again, so `./install.sh --extra inspect` must be used every time.
