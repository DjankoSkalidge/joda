# RF-DETR is a family with its own trainer

ADR 0007 named the family after `train`, not the training tool, so that a later `rf-detr` could train with something other than Ultralytics. RF-DETR (Roboflow's `rfdetr`) is a DETR with a DINOv2 backbone. A demo (`demos/rfdetr_train`) trained it on a Pool, exported it to ONNX and scored the export with a decoder of its own; that decoder's mAP agreed with rfdetr's own to within 0.003, which settled how its exports are read. So `joda train rf-detr` trains it, with rfdetr as a second Trainer next to Ultralytics.

- **The sizes with an Apache 2.0 licence only**: `rf-detr-nano`, `-small`, `-medium` (the default) and `-large-2026`, rfdetr's own names for its pretrained weights. Atto, Femto, Pico, XL and 2XL are under PML 1.0 and need `rfdetr[plus]`: commercial self-hosting needs Roboflow's Enterprise add-on. `rf-detr-large-2026` is the current Large; rfdetr's `rf-detr-large` is older, deprecated weights.
- **rfdetr is pinned**: it runs as `uvx --from rfdetr[train,onnx]==1.12.1`, its own environment, so PyTorch stays out of joda's (ADR 0007). Ultralytics runs `@latest`, but rfdetr's interface still changes from release to release (1.12 cannot read the `.ckpt` files of 1.11), so a new version is taken on purpose. A run records it as `trainer_version`, which replaces `ultralytics_version` (still read in older records).
- **Both Trainers run a side program**: each Trainer is two halves in `joda/trainers/`, the one joda imports (`rfdetr.py`, `ultralytics.py`) and the one that runs in the tool's own environment (`rfdetr_side.py`, `ultralytics_side.py`), started as `python -I <side>.py args.json` (`trainers/sides.py`) and writing its result as JSON. The Ultralytics snippet of ADR 0007, a string run with `python -c`, became `ultralytics_side.py` for this, and Ultralytics trains there too rather than with its `yolo` command (ADR 0032). `-I` keeps the side program's own folder off its import path, where `rfdetr.py` and `ultralytics.py` would hide the packages of the same names, and ignores `PYTHONPATH`.
- **Which Trainer trains a family is the family's**: `Family.trainer` names it (`ultralytics` or `rfdetr`) and a run's record keeps it, so `joda test` uses the same one for an old run.
- **Pretrained weights in the Weights cache** (ADR 0018): given an absolute path whose file name it knows, rfdetr downloads to that path, from `repo.roboflow.com`, and checks its MD5. joda gives it a path inside the cache, as it does for Ultralytics, and records the file's sha256. No Roboflow account or API key is needed for any of it.
- **The run's files in `weights/`**: rfdetr writes its checkpoints into the run's `weights/`, and the ONNX export goes there too, so `best_confidence` still finds the record two folders up from the export. The best weights are `checkpoint_best_total.pth`. rfdetr writes that file only when training ends, so a run that was stopped uses `checkpoint_best_ema.pth`, which rfdetr updates after every epoch that improves on val. One function, `best_weights`, says which file is a run's best, for every family (`best.pt` for Ultralytics). What rfdetr writes to resume training from, `last.ckpt` and `last_ema.pth` (670 MB for Medium), is deleted when training ends, however it ended: joda does not resume a run.
- **Continuing from an earlier run** (provisional): an Ultralytics `.pt` holds its architecture, an rfdetr `.pth` does not, so joda must know the size before it can load one. `--model RUN/weights/checkpoint_best_total.pth` takes the size from that run's record, two folders up, following a chain of such runs back to a pretrained name. A `.pth` without such a record is refused. This is to be looked at again once RF-DETR has been used for a while.

## Settings

A family now says which of the settings one run may change it takes (ADR 0024, 0026), under joda's names, and its Trainer turns them into its tool's. RF-DETR does not train with the shared settings: Ultralytics' `cache=ram` and `batch=0.85` mean nothing to rfdetr.

| Option | RF-DETR's default | rfdetr's setting |
|---|---|---|
| epochs | 100 | `epochs` |
| patience | 20 | `early_stopping=True`, `early_stopping_patience` |
| imgsz | the model's own: 384, 512, 576, 704 | `resolution`; a multiple of 32, as for Ultralytics |
| batch | `auto`; 4 on the CPU | `batch_size`; a number gets `grad_accum_steps` for about 16 images per step, as `auto` does |
| lr0 | 0.0001 | `lr` |
| weight_decay | 0.0001 | `weight_decay` |
| warmup_epochs | 0 | `warmup_epochs` |

rfdetr always trains with AdamW, so `optimizer` and `lrf` are refused for RF-DETR, as is `batch` as a share of GPU memory. `batch=auto` is rfdetr's own search for the largest batch that fits (on CUDA only), and is refused for Ultralytics. A `.pth` from an earlier run trains at its base model's size unless `imgsz` says otherwise.

## Scores

joda reports precision, recall and F1 at the Confidence threshold with the best mean F1, and mAP50 and mAP50-95, for each Label (ADR 0022). rfdetr's own `evaluate` gives mAP and an overall precision and recall only. So joda computes the scores itself (`joda/scoring.py`): rfdetr predicts on the Split's images in its own environment, and joda matches the Predictions to the Boxes in the label files, as inspect matches them (IoU 0.5, the most confident first), and interpolates AP at COCO's 101 recall points. The Confidence threshold is looked for between 0.05 and 0.95, the range inspect can show. ADR 0032 then scored every family this way, Ultralytics' too.

## Stopping

rfdetr does not handle Ctrl+C itself; `run_process` stops it as it stops Ultralytics, and the run is then what a stopped Ultralytics run is: asked (or with `-y`, told) to test and export the best weights so far, `checkpoint_best_ema.pth`.

## Considered Options

- **Score with rfdetr's own `evaluate` only**: no precision or recall per Label and no Confidence threshold, so inspect would start at its default and Compare runs would have gaps.
- **Score the ONNX export in joda**: the export would have to come before the test, and training would need ONNX Runtime.
- **A COCO Training set** (`structure --format coco`, foreseen in ADR 0007): rfdetr reads YOLO folders now. joda's `data.yaml` gained `nc:`, which rfdetr's documentation shows and Ultralytics ignores.
- **Copy rfdetr's best checkpoint to `best.pt`**: one name everywhere, but a `.pth` named `.pt` that Ultralytics cannot read, and a second copy of a 130 MB file.
- **The PML sizes**: smaller (Atto, Femto, Pico) or better (XL, 2XL), but under a licence that limits commercial use; left out until one is needed.

## Consequences

- A run of a new family can be added as a Family and a Trainer; nothing else in joda knows which tool trained a run.
- `joda train rf-detr` downloads PyTorch and rfdetr into uv's cache on first use, as `joda train yolo` does for Ultralytics.
- rfdetr's per-epoch scores are in `weights/metrics.csv`, not Ultralytics' `results.csv`; the Dashboard's epoch chart reads both.
- `detector.py` reads RF-DETR's exports for inspect: a stretched input with ImageNet's mean and std, and two outputs, by the metadata rfdetr writes into the file.
