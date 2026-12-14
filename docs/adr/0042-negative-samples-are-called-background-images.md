# Negative samples are called Background images

An image confirmed to hold none of the Labels was a **Negative sample**, and the share of them in a Split the **Negative ratio**. "Background image" is the name most detection tools and papers use for it (Ultralytics among them), so joda now uses it too: a **Background image**, and the **Background ratio**. The rename covers more than the wording. It also renames the CLI, the Dashboard's API and what joda writes to disk, so the old name does not stay in what a user types or opens:

- **CLI**: `--negatives` is `--backgrounds`, `--reserve-negatives` is `--reserve-backgrounds`, and `--status negative` is `--status background`. The old flags are gone, not aliased.
- **Metadata file**: `negative_ratio`, in `test_reserve` and in each of `earlier_draws`, is `background_ratio`.
- **Project log**: the count an `annotate` or `init` line saved without Boxes is `background`, not `negative`.
- **Training set record**: its `options` have `backgrounds` and `reserve_background_ratio`.

This came first as a version 5 of the Metadata file, which still read the old key. ADR 0043 dropped that before the first public release: the formats start again at version 1, with the new names only.

Scripts that pass `--negatives`, `--reserve-negatives` or `--status negative` have to be changed.

## Considered options

- **Rename only the wording**, and keep `negative_ratio` and the flags: no format change, but the old name would stay in every command and file a user reads.
- **Keep the old flags as aliases**: kinder to scripts, but two names for one setting in `--help` is what the rename is meant to end.
