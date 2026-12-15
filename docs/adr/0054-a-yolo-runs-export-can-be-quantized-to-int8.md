# A YOLO run's export can be quantized to INT8, and quantizing records its progress

ADR 0048 made FP16 Quantized models and left INT8 to an ADR of its own. INT8 quarters the export and is the fastest precision on a CPU, but it needs three things FP16 does not: images to calibrate on, a rule for which nodes stay FP32, and minutes of work. The prototype (`demos/quantize_run.py`) on a yolo26x run found that INT8 of the whole model found nothing at all. With the Detect head's decoding kept in FP32 it lost 0.005 mAP50-95 against the export, and the shared threshold moved from 0.34 to 0.25. So joda makes INT8 the second way, for the YOLO family only, because that is the only family the rule is known for. Because making it takes minutes, `joda quantize` now records how far it has got, so the Dashboard can show a progress bar.

- **`joda quantize PROJECT RUN --precision int8`** makes `models/int8/` next to `models/fp16/`, as ADR 0048 describes: built in a hidden folder, renamed into place, replacing the one made before, scored once against the export, with its own thresholds. Inspect and Suggestions use it as they use FP16.
- **YOLO runs only.** A run whose record does not say `family: "yolo"` is refused, with the reason: RT-DETR has not been tried, and RF-DETR's graph has no rule for what stays FP32. FP16 stays open to every family. Another family gets INT8 once its rule has been tried on a real run.
- **The Detect head's decoding stays FP32.** In an Ultralytics export the last `/model.N/` module is the Detect head. Its Convs are quantized. Everything else in it is not, and neither is any node outside a `/model.N/` module, which in an Ultralytics export is what comes after the head. That covers the anchors, the box decoding and the class sigmoid. Quantizing these squeezes box coordinates in pixels and confidences between 0 and 1 into the same 8 bits, which is what made the whole-model INT8 find nothing. An export with no node named `/model.N/...` is refused: it is not laid out as the rule expects.
- **Static INT8 by ONNX Runtime** (`onnxruntime.quantization.quantize_static`), after its `quant_pre_process`. The pre-processing skips its symbolic shape inference, which needs `sympy` and is for dynamic shapes; ONNX's own shape inference still runs. The format is QDQ, with weights as int8 per channel and activations as uint8. ONNX Runtime ships with the `quantize` extra, so joda adds no package. Like FP16, the model's input and output stay FP32, and the export's metadata is copied over when it is dropped.
- **Calibrated on 200 images of the run's val Split**, sampled with seed 0, so the same run gives the same model. A val Split with fewer images uses them all. The method is MinMax, which is what the prototype measured. The images are prepared by `joda.detector.letterbox`, as inspect, Suggestions and the scoring prepare them, so calibration sees what the model will see. The test Split is never used: it stays for scoring. An export with a dynamic input size is refused, because letterboxing needs a fixed one. The number of images and the method are fixed for now, not options.
- **Calibration runs in joda's own environment**, not in Ultralytics'. ONNX Runtime runs the FP32 export over the images to measure each layer's range, so neither torch nor Ultralytics is needed. ONNX Runtime writes its larger calibration copy of the model into the temporary folder, which joda points at the hidden folder the model is built in, so nothing of it is left outside the run, even when quantizing is killed. Calibration runs on the CPU, as the prototype measured it.
- **`method` in `joda_model.json`** says how it was made:

  ```json
  "method": {"tool": "onnxruntime.quantization", "tool_version": "1.32.0", "mode": "static", "format": "QDQ",
             "per_channel": true, "weights": "int8", "activations": "uint8", "calibrate": "minmax",
             "calibration": {"split": "val", "images": 200, "seed": 0},
             "kept_fp32": "detect-head-decoding", "kept_fp32_nodes": 41}
  ```

  The rest of the record is as in ADR 0048. Its version stays 1, because only `method` differs, and `method` was already the converter's own.
- **On the Dashboard**, Export and the run's Quantized models offer INT8 only for YOLO runs. The run summary lists the precisions a run can be quantized to once it has an ONNX export (`quantizable`), so the page does not repeat the family rule. The dialog says what INT8 is for: a quarter of the size, fastest on a CPU, a little less accurate, and minutes to make.

## Progress

ADR 0013 had only `train` record its running state, because it was the one command that ran for long. Quantizing to INT8 now runs for minutes too, so it records its progress the same way: in the run's folder, for the Dashboard to read. A run quantized in a terminal therefore shows its progress as well.

- **`joda_progress.json` in the run's folder**, written while the run's test lock (`joda_test.lock`) is held, and only by its holder: `{"step": "calibrating", "done": 120, "total": 2050}`. It is named after no command, because `joda test` holds the same lock and can write it the same way later.
- **One bar over every image pass, its total known before the first one:** calibrating (INT8 only), scoring the export on val and then on test, and scoring the Quantized model the same way. Converting takes seconds and is not a step. `step` names the pass that is running: `calibrating`, `scoring the export` or `scoring the INT8 model`.
- **Replaced atomically every 20 images**, and deleted when quantizing ends, however it ends. FP16 writes it too: its passes are the same, minus calibrating.
- **Read only while the test lock is held.** A file left by a killed process, with no lock behind it, is ignored, so a crash cannot leave a bar stuck part-way.
- **The run summary gets `progress`** (`{step, done, total}`, or null). The run's bar says how far it has got (`quantizing 45%`), and its fold-out shows a meter under its Quantized models, as it shows epochs while training. The Dashboard's polls update both: the runs list for the bar, and the fold-out's poll of a run being tested for the meter. No endpoint is added.

## Considered Options

- **INT8 of the whole model:** no rule per family, but on the prototype's yolo26x it found nothing.
- **Dynamic INT8** (weights only, activations quantized as the model runs): needs no calibration. But ONNX Runtime advises static quantization for convolutional models, and dynamic quantization is slower where INT8 is meant to be fast.
- **INT8 for every family at once:** RT-DETR and RF-DETR each need a rule of their own, tried on a real run. Refusing them now is a promise that is easy to keep. Guessing their rule would be a model that may find nothing.
- **Ultralytics' own INT8 export** (`int8=True`): Ultralytics would decide which nodes are quantized, and that choice is what separates losing 0.005 mAP50-95 from finding nothing. Quantizing in joda keeps the rule in joda, recorded in `method` and open to a rule per family later. Ultralytics' INT8 is also for TensorRT, OpenVINO, TFLite and other formats, not ONNX. It would mean a training tool, and its environment, for what ONNX Runtime does in place.
- **Calibration size and method as options:** the prototype measured MinMax on 200 images and nothing else. Options can come once another choice has been shown to be better.
- **Progress read from the command's stderr** by the server that started it: no new file, but it shows nothing for a run quantized in a terminal, and it is lost when the server restarts. That is what ADR 0013 decided against.

## Consequences

- An INT8 model's own threshold can sit well below its export's, as on the prototype: 0.25 against 0.34. Inspect and Suggestions use its own thresholds (ADR 0048), so this needs nothing more, but it is why the threshold is shown next to the export's.
- ONNX Runtime's CUDA provider runs QDQ models slower than FP16, or partly on the CPU. Scoring an INT8 model on a GPU machine can take longer than scoring its export. INT8 pays off where it is meant to run, on a CPU.
- Making an INT8 model of a large YOLO takes minutes: calibrating, then four passes of scoring.
