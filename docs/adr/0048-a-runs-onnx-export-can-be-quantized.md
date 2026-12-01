# A run's ONNX export can be quantized

A Training run's ONNX export stores its numbers as 32-bit floats (FP32). A copy at lower precision is smaller and, on the right hardware, faster: FP16 halves the file, INT8 quarters it. Each precision costs accuracy, and moves where each Label's Confidence threshold should be. A prototype on a yolo26x run (`demos/quantize_run.py`) showed how much: FP16 lost 0.001 mAP50-95 against the FP32 export, and its thresholds barely moved. INT8 with the Detect head's decoding kept in FP32 lost 0.005, and the shared threshold moved from 0.34 to 0.25. INT8 of the whole model found nothing at all. So jdas makes the copy, scores it, and keeps it with its own thresholds. This ADR covers FP16. INT8 gets its own ADR, built on this one.

- **`jdas quantize PROJECT RUN`** makes a Quantized model from the run's ONNX export (`weights/best.onnx`, the file its record names under `onnx`). `--precision` chooses which one: only `fp16` for now, and the default. A run without an ONNX export is refused, with `jdas train`'s export as the way out.
- **Each Quantized model has its own folder in the run, named by its precision:** `models/fp16/` holds `model.onnx` and `jdas_model.json`. It is built in a hidden folder in `models/` and renamed into place, so a reader never sees half a model. Making it again replaces the one before it. Deleting the run deletes its Quantized models with it (ADR 0020).
- **FP16 by ONNX Runtime's own converter** (`onnxruntime.transformers.float16`), which ships with ONNX Runtime, so jdas adds no converter package. The model's input and output stay FP32, so whatever runs it feeds it as it feeds the export. The converted model must load in ONNX Runtime before it is kept. The export's metadata (Label names, imgsz, the rfdetr layout) is copied over when the converter drops it, because `jdas.detector` reads the model by it.
- **Scored once, when it is made, and never again.** The Quantized model and the FP32 export are both scored the same way: run by ONNX Runtime through `jdas.detector`, scored by jdas (ADR 0032), on the run's own test Split (its val Split when it has none, as `jdas train` does). Each Label's threshold is chosen on the run's val Split (ADR 0033). Scoring the export too means the difference between the two is only what quantizing cost. Both sets of scores, with the `test_fingerprint` they were measured on, go into `jdas_model.json`, under `test` and `baseline`. The val Predictions are used and not kept. `jdas test` does not test Quantized models again: a Quantized model is an output of the run, made for running elsewhere, not a candidate still being compared.
- **Inspect and Suggestions use a Quantized model's own thresholds.** Given `models/fp16/model.onnx`, they read its `jdas_model.json` as they read a run's record for its export (ADR 0022, 0033, 0045).
- **One thing at a time with the GPU**, as `jdas test` does (ADR 0023): refused while any run in the Project trains or is tested or quantized. Quantizing holds the run's test lock (`jdas_test.lock`), so `jdas train` and `jdas test` wait for it in turn.
- **On the Dashboard**, a run's fold-out lists its Quantized models, a row per precision: size against the export, mAP50-95 with the difference to `baseline`, its own threshold, when it was made, and the path to `model.onnx` to copy it from. A note says when the run has been tested since on another Test reserve. A button per precision quantizes the run, or makes the model again (`POST /api/commands/quantize`). **Export**, under the Models hexagon, does the same from a dialog, as Train's (ADR 0044): a run with an ONNX export and a precision; it then opens that run in the Models panel. Inspect can use a Quantized model instead of the export (`precision` in the request). The run's bar is tagged with each precision it has, and says `quantizing` while it is. A Quantized model cannot be deleted on its own: making it again replaces it, and deleting the run deletes it.
- **ONNX Runtime and `onnx` as the `quantize` extra** (`./install.sh --extra quantize`). jdas itself does not depend on them, as with `inspect` (ADR 0006).

`jdas_model.json`, version 1 (ADR 0043):

```json
{
  "version": 1,
  "made": "2026-12-02T10:15:00",
  "command": "jdas quantize ~/birds 021-yolo26x",
  "precision": "fp16",
  "from": "weights/best.onnx",
  "from_sha256": "...",
  "sha256": "...",
  "size_bytes": 111600000,
  "method": {"tool": "onnxruntime.transformers.float16", "tool_version": "1.32.0", "keep_io_types": true},
  "labels": ["sparrow", "robin"],
  "imgsz": 640,
  "test": {"date": "...", "split": "test", "test_fingerprint": "...", "images": 412,
           "runtime": "onnxruntime 1.32.0", "scorer": "jdas", "overall": {}, "labels": [], "confidence": 0.35},
  "baseline": {"overall": {}, "labels": [], "confidence": 0.34}
}
```

`overall`, `labels` and `confidence` are in the shape a run's record keeps its tests in, so what reads those reads these too.

## Considered Options

- **INT8 in the same step**: one ADR fewer, but INT8 needs calibration images, a rule per Model family for which nodes stay FP32, and minutes of work. FP16 needs none of these and works for every family. The prototype showed INT8 works for YOLO; RT-DETR is untested, and RF-DETR's graph has no rule yet.
- **Quantized models in `weights/`, as `best.fp16.onnx`**: no new folder, but `weights/` belongs to the training tools. Each model's record would need a name of its own next to the others, and a model could not be copied elsewhere as one folder.
- **Testing again with `jdas test`**: Quantized models would stay comparable as the Test reserve grows, but every test would run every model of every run. The difference to the export, measured when it was made, is what decides whether it can be used.
- **Ultralytics' own FP16 export (`half=True`)**: halves in PyTorch, so no converter can get the types wrong. But it needs a GPU, works only for Ultralytics families, and runs a training tool for what ONNX Runtime does in seconds.
- **`onnxconverter-common`'s converter**: the usual one. On the prototype's yolo26x it made a model ONNX Runtime refused to load (a Cast around a Resize of the wrong type); ONNX Runtime's own converter is a maintained copy of it.

## Consequences

- A Quantized model's scores are from the Test reserve of when it was made. Once the run is tested again on a grown Test reserve, the run's newer scores and the Quantized model's are measured on different images. `baseline` is the comparison that stays valid; the Dashboard shows the run's newer tests apart from it.
- Making a Quantized model runs the export and the Quantized model each over the run's val and test Splits: minutes on a CPU for a large model.
- The Project log does not record it (ADR 0038): it changes no Pool and no run's scores.
