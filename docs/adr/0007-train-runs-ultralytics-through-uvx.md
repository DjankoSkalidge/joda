# Train runs Ultralytics through uvx, one subcommand per model family

`joda train FAMILY FOLDER [RUNS]` trains on a YOLO Training set by running Ultralytics as a separate program through `uvx --from ultralytics@latest` (with onnx, onnxslim and onnxruntime for the export), never by importing it. PyTorch is several GB and Ultralytics is AGPL-3.0, so neither becomes a joda dependency (as ADR 0006 decided for the model runner). Training runs the `yolo` command with its output going straight to the terminal; testing and exporting run a short Python snippet in the same environment, which writes its result to a JSON file for joda to read, so the terminal output is never parsed.

The first word after `train` names the model family, not the training tool: `yolo` and `rt-detr` both train with Ultralytics, while a later `rf-detr` would train with Roboflow's `rfdetr` and may need a COCO-format Training set (`structure --format`). Naming the family keeps defaults, help and validation per family, and the folder alone cannot say which family is meant.

## Considered Options

- **Import Ultralytics as an optional extra**: one process and direct access to results, but PyTorch and the AGPL licence inside the joda environment.
- **Detect the trainer from the folder** (`data.yaml` → Ultralytics): no extra word to type, but some families train from the same YOLO layout, so the folder cannot decide.
- **Parse the metrics from Ultralytics' log**: no snippet, but breaks with every change to its output format.

## Consequences

- `uv` must be on the PATH, and the first run downloads Ultralytics and PyTorch into uv's cache.
- `@latest` means the Ultralytics version can change between Training runs; each run records the version it used in `joda_train.json`.
- Python is pinned for every training tool (`uvx --python 3.12`, `UVX` in `trainers/sides.py`; added 2026-12-16): `uvx` ignores the repo's `.python-version` and takes the newest Python it finds, and onnxruntime had no build for 3.15 when that came out. A newer Python is taken on purpose.
- The first version always uses the same settings (`epochs=150 patience=30 imgsz=640 batch=0.85 cache=ram`, GPU when one is found); there are no options to change them. Amended by ADR 0021: a family can add settings of its own (RT-DETR adds `optimizer=AdamW lr0=0.0001 warmup_bias_lr=0.0`). Amended by ADR 0024: a run can change `epochs`, `patience`, `imgsz` and `batch` (`--epochs` and so on).
- Ultralytics runs with the runs folder as its working folder, so the pretrained weights it downloads land there. Superseded by ADR 0018: pretrained weights are kept in one Weights cache per machine.
- A Training set's `data.yaml` has no `path:` line, so Ultralytics uses the folder holding it and the set survives being moved; `joda train` refuses a `path:` that points elsewhere.
