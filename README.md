# jDAS

Data annotation and structuring: from a folder of images to a structured dataset.
Domain terms are defined in [GLOSSARY.md](GLOSSARY.md); design decisions in [docs/adr](docs/adr).

## Install

```bash
./install.sh          # uv sync + links `jdas` into ~/.local/bin (override with PREFIX=...)
```

## Annotate

```bash
jdas annotate ~/photos --labels cat,dog     # first run: --labels is required
jdas annotate ~/photos                      # later runs reuse the stored Label set
jdas annotate ~/photos --redo img_007.jpg   # re-open specific images for editing
```

Drag to draw a Box with the selected Label. Keys: `1`–`9` select a label, `Enter` Save & Next,
`S` Skip (image returns next session), `L` Lose (removes the image from the dataset for
good), `Ctrl+Z` undo; right-click deletes a Box. Everything is stored in `jdas_metadata.json`
in the folder.

> Images with an EXIF rotation tag are rewritten upright (JPEG quality 95) when saved or
> lost, so Box coordinates always match the pixels on disk (ADR 0003).

## Merge

```bash
jdas merge ~/sets/dogs ~/sets/guitars ~/sets/combined   # two or more folders, then the output
```

Copies every image except Lost ones into the output, renumbered `0001`, `0002`, … in the order
the folders are given (ADR 0005), with a new `jdas_metadata.json` and, if any input has one, a
merged `manifest.txt` under the new names. All folders must have the same Label set (in any
order). Byte-identical pictures are kept once. The output folder must not exist or be empty.

## Structure

```bash
jdas structure ~/yolo-training/images                  # writes ~/yolo-training/training_set
jdas structure ~/yolo-training/images out --val 0.2 --test 0.1 --negatives 0.1 --seed 42
```

Copies the annotated images into a YOLO Training set (`images/`, `labels/`, `data.yaml`)
divided into train/val[/test] Splits; Lost and Unannotated images are left out. `--negatives`
(default 0.1) is the share of Negative samples in every Split; surplus ones are left out.
If the folder has a `manifest.txt` from `dataset-picker`, frames from one video stay in
one Split (ADR 0004). The output folder must not exist or be empty. The seed and options are
recorded in `jdas_structure.json`, so the same Training set can be rebuilt.

## Develop

```bash
uv run pytest
```
