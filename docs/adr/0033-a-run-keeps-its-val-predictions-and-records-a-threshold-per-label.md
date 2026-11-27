# A run keeps its val Predictions and records a threshold per Label

A run is measured at one Confidence threshold for every Label, the one with the best mean F1 (ADR 0022). Labels can be calibrated very differently: in an RF-DETR run on hotdog and pizza, pizza's Predictions sat near 0.98 and hotdog's below 0.05, with both ranked perfectly. A threshold shared by both serves neither. And whoever uses a model, inspect or a later inference tool, needs each Label's threshold, chosen on images it is not measured on. Since jdas scores every run itself (ADR 0032), both can be had.

- **A run keeps its val Predictions**, in `predictions/val.json` in its folder (`jdas/stored_predictions.py`): the best weights' Predictions on its own val Split, as the training tool made them on whole images, down to 0.01 (`MIN_CONFIDENCE`), only of the Labels it trained on. Every val image is listed, one without Predictions with none, keyed by its path in the Training set, each Prediction a row `[label, cx, cy, w, h, confidence]`. A header says what they belong to: the weights' sha256, the image size, the floor and the Labels; a file that does not fit the weights, or the val images, is made again.
- **Only val is kept.** A run's val Split never changes, and every test of it needs the val Predictions, so they are made once. The test Predictions are used while testing and not kept: the Test reserve grows, and a test's scores are recorded anyway.
- **Each Label gets a threshold of its own, chosen on val and measured on test.** Each test, the run's own and every `jdas test`, chooses for each Label the threshold where its F1 on val is best, in steps of 0.01 from 0.05 to 0.95, the lowest on a tie (`scoring.own_thresholds`). It then measures that Label's precision, recall and F1 on the test Split there, and records them in its Label row as `own`: `{"confidence", "precision", "recall", "f1"}`. Everything recorded before stays as it was, the shared threshold and the scores at it included, so tests stay comparable with older ones. A Label without val Boxes has `own: null`.
- **When.** The test step predicts the test Split, then makes `val.json` if there is none that fits, then scores. All of it is testing: a stop during it is `stopped_during: "test"`, and `val.json` is written atomically, so a stopped test leaves none. A run without a test Split is scored on val (with the warning it already gets), and its own thresholds are chosen and measured on val too, from one prediction.
- **Older runs.** `jdas test` tests a run again on a Test reserve it was tested on when that test's Label rows have no `own`, so `jdas test --all` once gives every run its `val.json` and its own thresholds. A run whose Training set is gone, or no longer has a val Split, is tested with `own: null` for every Label and a warning; that test counts as done.
- **The Dashboard** shows each Label's own threshold, and its F1 there, in a run's per-Label scores. Compare runs and inspect still use the shared threshold; inspect starting at each Label's own threshold is a later decision.

## Considered Options

- **Choose each Label's threshold on test**: one prediction fewer, but the threshold would be chosen on the images it is measured on, which flatters the scores, more so per Label than for one threshold (ADR 0022).
- **Keep every test's Predictions too**: new scores could then be computed for old tests without the GPU, but they go stale as the Test reserve grows, and `jdas test --all` gives every run new scores on the current reserve anyway.
- **Replace the shared threshold by the Labels' own**: simpler to read, but every score before it would mean something else.
- **Compute the thresholds in the Dashboard from `val.json`**: no record change, but the Dashboard would score, and the thresholds would stand apart from the test scores measured at them.

## Consequences

- A test predicts val once more per run: seconds on a small Pool.
- A Label whose val Predictions are all below 0.05 gets 0.05, and its test scores show what that costs: a lower threshold than inspect can show is not chosen.
- An inference tool can choose its own operating points (a precision or recall it must reach, per Label) from `val.json`, without the GPU, as long as it runs the same weights.
