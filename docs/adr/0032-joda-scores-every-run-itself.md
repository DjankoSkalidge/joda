# joda scores every run itself

ADR 0031 scored RF-DETR runs with joda's own scorer (`joda/scoring.py`), since rfdetr gives no per-Label precision and recall and no Confidence threshold, and left YOLO and RT-DETR runs with Ultralytics' scores. Two runs of different families were so scored by different code: Ultralytics matches a Prediction to the Box it overlaps most, joda the most confident Prediction first, as inspect does, and they interpolate AP and look for the threshold differently. Every family is now scored by `scoring.py`, so scores compare exactly across families, and a new score (an mAP over another band of IoUs, a per-Label threshold) is added in one place for all of them.

- **A Trainer predicts; joda scores.** The Trainer protocol's `evaluate` became `predict`: the Predictions of a model on a list of images, down to confidence 0.01 (`MIN_CONFIDENCE`), by Label name. `train.evaluate` reads the Split's label files, scores the Predictions and makes the Evaluation, for `joda train` and `joda test` alike. `ultralytics_side.py` predicts with `model.predict`, as `rfdetr_side.py` does with rfdetr's; Ultralytics' `model.val()` and the reading of its F1 curve are gone.
- **Ultralytics trains in its side program too.** Its `train` action calls `model.train(...)`, which is what the `yolo detect train` command calls, with the same settings and output. The settings go as JSON, so they keep their types instead of being read back from `key=value` text. Both Trainers are now the same shape: download, train, predict and export in a side program, started the same way (`trainers/sides.py`).
- **Which scores are joda's is recorded.** A test scored by joda has `"scorer": "joda"`, in `metrics` and in each of `tests`. `joda test` tests a run again on a Test reserve it was already tested on when that test has no scorer, so `joda test --all` once gives every run joda's scores. A run's own test, in `metrics`, is never changed (ADR 0023).
- **The epoch curves stay the tool's own.** The val scores of each epoch, in Ultralytics' `results.csv` and rfdetr's `metrics.csv`, are what each tool measures while it trains: scoring every epoch here would mean predicting on val after each one, outside the tool's training loop.

On the hotdog and pizza run `001-yolo11s`, joda's mAP50-95 equals Ultralytics' to three decimals (0.986). mAP50 is 1.000 where Ultralytics says 0.995: its interpolation never reaches 1. Per Label, the scores move by about 0.01, all of it at IoU 0.95, where a Box found at 0.945 rather than 0.952 is a miss: `model.predict` and `model.val()` pad the images a little differently.

## Considered Options

- **Keep each tool's scores** (ADR 0031): no change to existing runs, but cross-family comparisons carry a caveat, and every new score must be found in, or added to, each tool's output. `@latest` Ultralytics could also rename the attributes the F1 curve was read from at any release (ADR 0022 already had to allow for that).
- **Score Ultralytics from `model.val()`'s own matches**: fewer changes, but still Ultralytics' matching, not inspect's.
- **Train Ultralytics with its `yolo` command still** (ADR 0007): it works, but leaves the two Trainers with different shapes for no gain.

## Consequences

- YOLO and RT-DETR scores from before this differ slightly from those after it; a run's newest test says which scorer made it.
- A Trainer is smaller: a new family's Trainer needs to predict, not score.
- Ultralytics no longer writes its val plots (`test/`, `val/`) into a run's folder after training; the plots of its own last val, in the run's folder, remain.
