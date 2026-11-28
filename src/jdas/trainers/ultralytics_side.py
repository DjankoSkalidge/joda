"""The half of the Ultralytics Trainer that runs in Ultralytics' own environment (ADR 0031, 0032).

Never imported by jdas.

    python -I ultralytics_side.py ARGS.json

ARGS.json names the action, download, train, predict or export, and what it needs. Every
action but train writes its result as JSON to the file ARGS names as `out`; train's result
is its exit code and the files it writes into the run's folder.
"""

import json
import sys
from pathlib import Path

args = json.loads(Path(sys.argv[1]).read_text())

import ultralytics  # noqa: E402  after reading the arguments: importing it takes a while

result = {"version": ultralytics.__version__}

if args["action"] == "download":
    from ultralytics.utils.downloads import attempt_download_asset

    result["path"] = str(Path(attempt_download_asset(args["name"])).resolve())

elif args["action"] == "train":
    # What `yolo detect train` does, with the settings as JSON rather than key=value text.
    model = getattr(ultralytics, args["model_class"])(args["model"])
    model.train(data=args["data"], **args["settings"], device=args["device"], project=args["project"],
                name=args["name"], exist_ok=True)
    sys.exit(0)

elif args["action"] == "predict":
    model = getattr(ultralytics, args["model_class"])(args["weights"])
    predictions = {}
    paths = args["images"]
    for start in range(0, len(paths), 8):
        batch = paths[start:start + 8]
        found = list(model.predict(batch, imgsz=args["imgsz"], device=args["device"], conf=args["threshold"],
                                   verbose=False))
        if len(found) != len(batch):  # an image without a result would count as one without Predictions
            sys.exit(f"Ultralytics gave {len(found)} results for a batch of {len(batch)} images")
        for path, r in zip(batch, found, strict=True):
            boxes = r.boxes
            # By name: the model's own names are the Labels of the run, by class ID.
            predictions[path] = [
                [r.names[int(c)], cx, cy, w, h, confidence]
                for (cx, cy, w, h), c, confidence
                in zip(boxes.xywhn.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True)
            ]
        print(f"\rpredicted {min(start + 8, len(paths))}/{len(paths)} images", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    result["predictions"] = predictions

elif args["action"] == "export":
    model = getattr(ultralytics, args["model_class"])(args["weights"])
    result["onnx"] = str(model.export(format="onnx", imgsz=args["imgsz"]))

else:
    sys.exit(f"unknown action {args['action']!r}")

Path(args["out"]).write_text(json.dumps(result))
