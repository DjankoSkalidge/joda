# Negative samples are called Background images

An image confirmed to hold none of the Labels was a **Negative sample**, and the share of them in a Split the **Negative ratio**. "Background image" is the name most detection tools and papers use for it (Ultralytics among them), so jdas now uses it too: a **Background image**, and the **Background ratio**. The rename covers more than the wording. It also renames the CLI, the Dashboard's API and what jdas writes to disk, so the old name does not stay in what a user types or opens:

- **CLI**: `--negatives` is `--backgrounds`, `--reserve-negatives` is `--reserve-backgrounds`, and `--status negative` is `--status background`. The old flags are gone, not aliased.
- **Metadata file**: `negative_ratio`, in `test_reserve` and in each of `earlier_draws`, is `background_ratio`. That is version 5.
- **Project log**: the count an `annotate` or `init` line saved without Boxes is `background`, not `negative`.
- **Training set record**: its `options` have `backgrounds` and `reserve_background_ratio`.

## Old files are read, and rewritten with the new name

- **Metadata file**: versions 1 to 4 are still read, with `negative_ratio`. The next write is version 5, with `background_ratio`. A version 5 file with `negative_ratio` is damaged.
- **Project log**: a line with `negative` is read as `background`, as `lost` is read as `discarded`. Lines are never rewritten.
- **Training set records** of earlier runs keep `negatives` and `reserve_negative_ratio`. Nothing reads those options back, so they are left as they are.

## Consequences

- Every Pool is written in version 5, so ADR 0035's and ADR 0037's "the oldest version that holds it" ends. A Pool an updated jdas has written cannot be opened by an older one, even if it was never reshuffled or made proportional. Every version 5 file also records the Reserve draw.
- Scripts that pass `--negatives`, `--reserve-negatives` or `--status negative` have to be changed.

## Considered options

- **Rename only the wording**, and keep `negative_ratio` and the flags: no format change, but the old name would stay in every command and file a user reads.
- **Keep the old flags as aliases**: kinder to scripts, but two names for one setting in `--help` is what the rename is meant to end.
