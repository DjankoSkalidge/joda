# Inspect can show only the Mistakes

Inspecting a whole Pool with the Ground Truth on means paging through hundreds of images where the model is right to find the few where it is not. Those few are what an Inspection is for: they point at a box drawn wrong, or at pictures the model needs more of.

So inspect can show only the **Mistakes**: annotated images and Background images whose Predictions at the Confidence threshold disagree with their Ground Truth. `joda inspect --mistakes` starts with it on, the Dashboard's Inspect forms have an "Only Mistakes" checkbox that passes it, and `W` toggles it in the window.

- **Matching** (`inspection.compare`): Predictions are taken most confident first; each takes the unmatched Ground Truth Box with its Label that it overlaps most, when their IoU is at least 0.5 (as mAP50). A Ground Truth Box left over is **missed**, a Prediction left over is **extra**; any Prediction on a Background image is extra. A wrong Label is one missed and one extra, not a kind of its own. The IoU is fixed, not an option.
- **Judged images**: only annotated images and Background images, from a Pool's Metadata file or from YOLO label files. Incomplete images are not judged: their unchecked Labels would show as missed. Unannotated and Discarded images have nothing to judge by, and neither has an image the model failed on.
- **Scanning, not precomputing**: inspect runs the model only on the image shown. With Mistakes on, `→`/`←` run it ahead, one image per Tk `after` step, until the nearest Mistake (`inspection.Scan`). Nothing waits at start, but the count of Mistakes is never known; the status line shows "checking i / N…", and `Esc` stops the scan on the last image checked (a second `Esc` closes). With nothing found, the window stays put and says "no more Mistakes after this at threshold 0.xx". Predictions are cached per image, so going back costs nothing.
- **The threshold is live**: a scan judges at the threshold when it runs. Moving the slider never moves you; the status line then says "not a Mistake at 0.xx".
- **Shown**: "N missed · M extra" in the status line. Ground Truth is not switched on for you, and unmatched boxes get no outline of their own.
- **With `--status`**: both apply. `--status` naming no judged status is refused, and inspect prints how many of the images shown can be judged. A folder without Ground Truth is refused, before the model loads, and its window has no `W`.
- **Continuing**: the printed command has `--mistakes` when `W` was on as the window closed, whatever it started with. Its options now go before a `--`, as the Dashboard starts inspect with one.

The same change puts a **TEST RESERVE** badge on Test reserve images in a Pool, Mistakes on or off, so a Mistake the model never trained on is told apart from one it did. A test Split shows no badge: every image there is a test image.

## Considered Options

- **Run the model on every image first**, then browse the Mistakes with an exact count: minutes of waiting on a large Pool before the first image, and the count goes stale as soon as the threshold moves.
- **Count only misses, or only extras**: both are worth fixing, and the status line tells them apart.
- **A configurable IoU**: one more knob nobody would tune; 0.5 matches the mAP50 the Dashboard shows.
- **Judge Incomplete images on their Checked Labels only**: possible, but every Prediction of an unchecked Label would need ignoring; left until it is missed.

## Consequences

- On the Dashboard's test Split the Ground Truth is the label files written when the run trained; boxes fixed since are not seen there, but they are in the Pool.
- `GroundTruth` gained `in_test_reserve`; label files always say no.
