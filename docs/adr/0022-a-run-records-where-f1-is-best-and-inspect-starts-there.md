# A run records where F1 is best, and inspect starts there

Updated by ADR 0033: each Label also gets a threshold of its own, chosen on val, beside the shared one.

A detector gives every Prediction a confidence, and a Confidence threshold decides which ones count: lower finds more objects (recall), higher keeps fewer false ones (precision). When Ultralytics tests a model it tries every threshold from 0 to 1 and reports precision and recall at the one where F1, their balance, is best (the mean F1 over the Labels, smoothed). mAP does not depend on a threshold.

jdas recorded that precision and recall, but not the threshold they were measured at, nor F1. Now the test step also records:

- **`metrics.confidence`**: the threshold where F1 was best. It is one threshold for every Label, as Ultralytics picks it, so it is recorded once, not per Label.
- **`f1`**: in the overall scores and per Label, at that threshold.

Both are read from Ultralytics' results in the test snippet (`box.f1`, and `box.px` with `box.f1_curve` for the threshold). Ultralytics runs as `@latest` (ADR 0007), so anything missing or impossible (not between 0 and 1) is recorded as null rather than failing the test.

**inspect starts at that threshold.** `jdas inspect MODEL` without `--min-confidence` looks for the Training run MODEL is the export of: the record two folders up (`runs/<run>/weights/best.onnx`), which must name that file. It starts at the run's threshold, kept within the slider's range (0.05 to 0.95), and says so. A model outside a run, or a run without the threshold, starts at 0.25 as before. `--min-confidence` still wins. The Dashboard starts inspect without it unless one is typed in, so it gets the same start.

The Dashboard shows the threshold under a run's scores and F1 as a column, and Compare runs shows both, with the threshold as a setting rather than a score: higher is not better.

## Why it matters, also for RT-DETR

RT-DETR is tested by the same Ultralytics code, so it has both numbers. Its confidences sit on a different scale from YOLO's (it predicts no duplicate boxes to suppress, and its scores tend to be lower), so its best threshold is often far from 0.25. Inspecting it at 0.25 would make it look worse than its scores say. A threshold does not carry over between models, least of all between families.

## Considered Options

- **Show only F1, and keep 0.25 for inspect**: no change in behavior, but each model would still be inspected where it may not be at its best.
- **A threshold per Label**: Ultralytics picks one threshold for all Labels, and inspect has one slider.
- **Pick the threshold on val instead of test**: an honest test score would need it, since choosing the threshold on the test Split flatters the F1 a little. But Ultralytics picks it on the Split it scores, and as a starting point for inspect it does not need to be independent.

## Consequences

- Runs tested before this have no threshold and no F1: they show "–", and inspect starts them at 0.25 until `jdas test` tests them again (ADR 0023). Inspect then starts at the newest test's threshold.
- The F1 and the precision and recall beside it are slightly optimistic: the threshold was chosen on the images they are measured on.
- The command printed to continue an Inspection has no `--min-confidence` when none was typed, so continuing starts at the run's threshold again, not where the slider was left.
