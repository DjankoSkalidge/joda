# Inspect can add Predictions from tiles

A model sees an image letterboxed to its input size: a 4000×3000 photo inspected with a 640 model is shrunk about 6×, and a 30 px object becomes 5 px and is missed. Those small objects are often the Boxes still missing from a Pool.

So inspect can also run the model on **tiles**: overlapping crops of the image the size of the model's input, at full resolution (`joda/tiling.py`). `T` toggles it in the window, `joda inspect --tiled` starts with it on, and `--tile-overlap` (0.05 to 0.75, default 0.2) sets how much of a tile the next one shares. A Prediction found on a tile is tagged ▪, and the status line counts them.

- **Added to the whole image's, never replacing them**: the model still runs on the whole image first, and a tile only adds what it finds that the whole image did not. The whole image's Predictions are the ones the run's threshold was measured on (ADR 0022).
- **Cut objects are dropped**: a tile's Prediction touching one of the tile's inner edges (within 2 px) is of an object cut there. An object smaller than the overlap is always whole in a neighbouring tile; a larger one is left to the whole image.
- **Merged on intersection over the smaller box (IoS)**, not IoU, from 0.5: a part of an object has a low IoU with the whole but an IoS near 1. A tile Prediction mostly inside a whole-image Prediction of its Label is dropped, however confident; of two tile Predictions mostly inside one another, the more confident is kept. This is SAHI's matching; SAHI itself is not used, as it would bring OpenCV, matplotlib and shapely for a few dozen lines.
- **At the Confidence threshold**: the merge is made of the Predictions at the threshold, again when it moves, so a whole-image Prediction below it never hides a tile's above it.
- **Lazy and cached apart**: tiles run only on an image shown with tiles on, and are kept separately from the whole image's, so toggling never runs the model again. An image that fits in one tile has no tiles. A tile failing shows an error and leaves the image unjudged, as the whole image failing does.
- **Mistakes follow the toggle**: with tiles on, Mistakes are judged with the tile Predictions included.
- **Continuing**: the printed command has `--tiled` when tiles were on as the window closed.
- **The Dashboard** passes no option: its inspect windows start with tiles off and `T` turns them on.

`detector.py` gained only `Detector.input_size`, the tile size; tiles are run through its public `predict`, so it stays the copy of the other tool's it is (ADR 0006).

## Considered Options

- **SAHI**: does all of this and more, but its base install adds OpenCV, matplotlib and shapely to a joda whose core is numpy and Pillow, and it would still need a wrapper around our ONNX Runtime model. Its run-both-passes call would also not cache the whole image's pass apart.
- **Merging boxes into their union** (SAHI's greedy NMM): pieces of one object become one box, but the box can grow beyond the object. Dropping cut Predictions and keeping the whole image's is simpler to reason about; a prototype on real Pools could change this.
- **A command of its own** (`rolling-window-inspect`): it would repeat every option of inspect; a toggle lets one image be compared with and without tiles.
- **Tiles on the GPU in one batch**: faster, but needs a model exported with a dynamic batch size; left until tiles are found worth it.

## Consequences

- With tiles on, inspect no longer shows exactly what another tool will find, nor what a run's test scores measure: those see whole images. Tiles are a help for finding Boxes to draw, not a score of the model.
- A model trained on whole images sees its objects about as many times larger in a tile as the image was shrunk; it may find large objects worse there, which the whole image's Predictions cover.
- A tile is a run of the model: a 4000×3000 image at 640 is 48 tiles, seconds on the CPU, so a Mistakes scan with tiles on is slow. The window says "running the model on tiles…" meanwhile.
