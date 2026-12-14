# Source groups come from the Pool's Manifest

Superseded by ADR 0009: video frames are no longer grouped.

Near-duplicate frames from one video must stay in one Split, or validation scores look better than the model really is (data leakage). When the Pool holds a Manifest (`manifest.txt`, first line starting with `# joda-pool-manifest`), the structuring tool reads it and treats all frames sharing a video source (`path@seconds`, same path) as one Source group. The Manifest is optional: without it, or with a foreign `manifest.txt` (ignored with a warning), every image is its own Source group.

## Considered Options

- **No grouping**: simplest, but silently inflates val scores for video-frame Pools, the main way images get into a Pool.
- **Guess groups from filenames**: picked pictures are numbered (`0001.jpg`), so filenames carry no source information.
- **A separate grouping file**: would need its own tooling; the Manifest already records exactly this.

## Consequences

- The Manifest format was first defined by `dataset-picker`, a separate tool. That tool has since moved into joda as `add-to-pool`, so joda now owns the format in one place (`joda/manifest.py`). The marker was `# dataset-picker` until it was renamed to `# joda-pool-manifest`. Only the new marker is read: a Manifest written before the rename counts as a foreign `manifest.txt` until its first line is changed by hand.
