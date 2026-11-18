# Source groups come from dataset-picker's manifest.txt

Near-duplicate frames from one video must stay in one Split, or validation scores look better than the model really is (data leakage). When the Dataset folder holds a `manifest.txt` written by `dataset-picker` (first line starts with `# dataset-picker`), the structuring tool reads it and treats all frames sharing a video source (`path@seconds`, same path) as one Source group. The manifest is optional: without it, or with a foreign one (ignored with a warning), every image is its own Source group.

## Considered Options

- **No grouping**: simplest, but silently inflates val scores for video-frame datasets, the main way images get into a Dataset folder.
- **Guess groups from filenames**: dataset-picker numbers its pictures (`0001.jpg`), so filenames carry no source information.
- **A jdas-owned grouping file**: would need its own tooling; dataset-picker already records exactly this.

## Consequences

- jdas depends on the manifest's line format (`<name>\t<source>[@<seconds>]`); a format change in dataset-picker must be mirrored here.
