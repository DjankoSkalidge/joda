"""The half of the RF-DETR Trainer that runs in rfdetr's own environment (ADR 0031); never imported by jdas.

    python -I rfdetr_side.py ARGS.json

ARGS.json names the action, download, train, predict or export, and what it needs. Every
action but train writes its result as JSON to the file ARGS names as `out`; train's result
is its exit code and the files it writes into `output_dir`.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

args = json.loads(Path(sys.argv[1]).read_text())

import rfdetr  # noqa: E402  after reading the arguments: importing it takes a while

model_class = getattr(rfdetr, args["model_class"])
result = {"version": version("rfdetr")}
size = {"resolution": args["resolution"]} if args.get("resolution") else {}
device = {"device": args["device"]} if args.get("device") else {}

if args["action"] == "download":
    # Building the model downloads its pretrained weights to this path, checking their MD5.
    model_class(pretrain_weights=args["weights"])
    if not Path(args["weights"]).is_file():
        sys.exit(f"rfdetr did not download {Path(args['weights']).name}")

elif args["action"] == "train":
    train = args["train"]
    model = model_class(pretrain_weights=args["weights"], resolution=train["resolution"], **device)
    model.train(dataset_dir=args["dataset_dir"], output_dir=args["output_dir"], **train)
    sys.exit(0)

elif args["action"] == "predict":
    from PIL import Image, ImageOps

    model = model_class(pretrain_weights=args["weights"], **size, **device)
    labels = args["labels"]
    predictions = {}
    paths = args["images"]
    for start in range(0, len(paths), 8):
        batch = paths[start:start + 8]
        images = [ImageOps.exif_transpose(Image.open(path)).convert("RGB") for path in batch]
        found = model.predict(images, threshold=args["threshold"])
        found = found if isinstance(found, list) else [found]  # one Detections for a batch of one
        if len(found) != len(batch):  # an image without a result would count as one without Predictions
            sys.exit(f"rfdetr gave {len(found)} results for a batch of {len(batch)} images")
        for path, image, detections in zip(batch, images, found, strict=True):
            width, height = image.size
            names = detections.data.get("class_name") if detections.data else None
            rows = []
            for i, (x0, y0, x1, y1) in enumerate(detections.xyxy.tolist()):
                # By name where rfdetr gives one, so a shift in its class numbers cannot mislabel a Box.
                label = str(names[i]) if names is not None else labels[int(detections.class_id[i])]
                rows.append([label, (x0 + x1) / 2 / width, (y0 + y1) / 2 / height,
                             (x1 - x0) / width, (y1 - y0) / height, float(detections.confidence[i])])
            predictions[path] = rows
        print(f"\rpredicted {min(start + 8, len(paths))}/{len(paths)} images", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    result["predictions"] = predictions

elif args["action"] == "export":
    model = model_class(pretrain_weights=args["weights"], **size)
    output = Path(args["output_dir"])
    before = {p: p.stat().st_mtime for p in output.glob("*.onnx")}
    model.export(output_dir=str(output), verbose=False)  # verbose prints the whole graph, thousands of lines
    written = [p for p in output.glob("*.onnx") if before.get(p) != p.stat().st_mtime]
    if not written:
        sys.exit(f"the export wrote no .onnx file into {output}")
    result["onnx"] = str(max(written, key=lambda p: p.stat().st_mtime))

else:
    sys.exit(f"unknown action {args['action']!r}")

Path(args["out"]).write_text(json.dumps(result))
