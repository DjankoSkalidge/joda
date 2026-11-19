# jDAS

Data annotation and structuring: from your own photos and videos to a Training set for an
object-detection model.

Domain terms are defined in [GLOSSARY.md](GLOSSARY.md); design decisions in [docs/adr](docs/adr).
The workflow: **add-to-pool** → **annotate** → (**merge** Pools) → **structure** into a Training set,
then train a model ([training101.md](training101.md)) and **inspect** what it finds.

## Install

```bash
./install.sh          # uv sync + links `jdas` into ~/.local/bin (override with PREFIX=...)
```

`add-to-pool` needs `ffmpeg` to read video frames; without it, videos are skipped.
`inspect` needs ONNX Runtime, an optional extra: install with `./install.sh --extra inspect`, and
pass `--extra inspect` again on every later run, or `uv sync` removes it (ADR 0006).

## Add to a Pool

Picks a random selection of images and video frames from your Source Media (subfolders
included) and adds them to a Pool as numbered JPEGs, ready to annotate.

```bash
jdas add-to-pool ~/media/Cars ~/yolo-training/pool --count 500
jdas add-to-pool ~/media/Cars ~/yolo-training/pool --count 200 --filter-blur   # add more later
```

| Option | Effect |
|---|---|
| `POOL` | The Pool, created if missing. A folder that holds other files but is not a Pool (no `manifest.txt` or `jdas_metadata.json`) is refused |
| `--count N` | Add at most N pictures (required); fewer when the Source Media runs out, with a warning |
| `--types TYPE` | `images`, `videos` (frames only) or `both` (default) |
| `--share-type TYPE` | How the picks are divided among folders, see below (default `equal`) |
| `--seed N` | Repeat an earlier selection; without it a new seed is chosen and written to the Manifest |
| `--min-size N` | Skip images and videos whose shorter side is under N px (default 320, half of YOLO's 640 training size) |
| `--filter-blur [N]` | Skip blurry pictures, see below; N defaults to 50 |
| `--ignore PATTERN` | A filename or glob pattern never to pick, e.g. `car.png` or `'IMG_*'`; case-insensitive; repeat for more |
| `--ignore-folder PATTERN` | Skip every folder whose name matches the glob pattern, at any depth, with everything inside it, e.g. `'screens*'`; case-insensitive; repeat for more |
| `--verbose` | Show per-file detail, including why a file was skipped |

Put the folders before the options: `--filter-blur` may take a number, so `--filter-blur /path`
would be read as its value.

### What gets picked

- Every folder that directly holds images or videos gets a share of the count, at any depth
  (`Alice/2020` and `Alice/2021` are two shares). Loose files in the source folder are one more share.
  - `equal`: every folder the same number. A folder with fewer items gives all it has, and the
    rest is divided among the others. With 5,000, 200 and 20 items and `--count 300`, that is
    140, 140 and 20.
  - `square`: in proportion to the square root of a folder's size, so big folders get more, but
    far less than their size would say (237, 48 and 15 in the example).
  - `random`: no shares; all Source Media together, picked from at random.
- A video counts as one item and gives one frame from a random moment between 10% and 90% of its
  length. Only when every item has been used do videos give more frames, at least 10% of their
  length apart.
- Skipped, and replaced by another pick from the same folder: unreadable files, images and videos
  under `--min-size`, videos shorter than 1 second, and pictures that are too dark (mean
  brightness under 8%), too light (over 92%) or too flat (the 5th to 95th percentile brightness
  under 10% apart). A video gets 3 tries at other moments before it is given up.
- Never picked: hidden files and folders, `profile.png` (written by another tool into media libraries),
  filenames matching `--ignore`, folders matching `--ignore-folder` (and everything in them), the
  Pool itself, and any other Pool inside the source folder.

### The pictures

Every picture is a JPEG at quality 95, at full resolution, turned upright according to its EXIF
orientation, with transparent areas made white. No metadata is copied, so camera details and
locations in your photos stay out of the Pool. Numbering continues after the highest numbered
image already in the Pool (`0001.jpg`, `0002.jpg`, ...), whatever its extension.

### Blur filter

`--filter-blur N` measures the sharpness of a greyscale copy scaled to 640 px wide (the variance
of its Laplacian) and skips pictures that score under N:

| Score | Looks like |
|---|---|
| under 20 | Heavily blurred or out of focus |
| 20–50 | Soft, or with motion blur |
| 50–100 | Acceptable |
| over 100 | Sharp |

Some blur is realistic, and a model that never saw it does worse on it, so the filter is off by
default. A low value such as 20 only drops the worst pictures. The scores in `--verbose` output
help to choose N for your Source Media.

### The Manifest

Every run adds a block to the Pool's `manifest.txt`: the date, the command, the source folder,
the seed and every option, then one line per picture, then the number written:

```
# dataset-picker run 2026-11-16T14:39:22
# command: jdas add-to-pool /media/Cars /home/you/yolo-training/pool --count 300
# source: /media/Cars
# seed: 1234567
# options: --count 300 --types both --share-type equal --min-size 320 --filter-blur off
0001.jpg	/media/Cars/Garage/IMG_2041.jpg
0002.jpg	/media/Cars/Garage/trip.mp4@83.250
...
# written: 300 of 300
```

Picture and source are separated by a tab. `@83.250` is the moment, in seconds, a video frame was
taken from. The first line still says `dataset-picker`, the tool's name before it moved here from
dataset-picker, so Manifests written by either work. Adding again never picks a source listed in the
Manifest: no image twice, and no second frame from a video until fresh Source Media runs out. A
Pool without a Manifest (e.g. filled by hand) gets one, with a warning that its existing images
have no recorded source.

## Annotate

```bash
jdas annotate ~/yolo-training/pool --labels cat,dog     # first run: --labels is required
jdas annotate ~/yolo-training/pool                      # later runs reuse the stored Label set
jdas annotate ~/yolo-training/pool --redo 0007.jpg      # re-open specific images for editing
```

Drag to draw a Box with the selected Label. Keys: `1`–`9` select a label, `Enter` Save & Next,
`S` Skip (image returns next session), `L` Lose (keeps the image out of every Training set for
good), `Ctrl+Z` undo; right-click deletes a Box. Everything is stored in `jdas_metadata.json`
in the Pool.

**Adding a Label later:** pass the full set with the new Label at the end, e.g.
`jdas annotate ~/yolo-training/pool --labels cat,dog`. Every image annotated before is now
*Incomplete* (not yet checked for `dog`) and comes back in the queue, with its Boxes shown, the
new Label preselected and `check: dog` in the status line. Save & Next marks it checked for every
Label. You can stop and resume as usual; `structure` leaves Incomplete images out until then.

> Images with an EXIF rotation tag are rewritten upright (JPEG quality 95) when saved or
> lost, so Box coordinates always match the pixels on disk (ADR 0003).

## Merge

```bash
jdas merge ~/pools/dogs ~/pools/guitars ~/pools/combined   # two or more Pools, then the output
```

Copies every image except Lost ones into the output, renumbered `0001`, `0002`, … in the order
the Pools are given (ADR 0005), with a new `jdas_metadata.json` and, if any input has one, a
merged `manifest.txt` under the new names. All Pools must have the same Label set (in any
order). Byte-identical pictures are kept once. The output folder must not exist or be empty.

## Structure

```bash
jdas structure ~/yolo-training/pool                  # writes ~/yolo-training/training_set
jdas structure ~/yolo-training/pool out --val 0.2 --test 0.1 --negatives 0.1 --seed 42
jdas structure ~/yolo-training/pool small --count 300    # about 300 images, e.g. for a quick test run
```

Copies the annotated images into a YOLO Training set (`images/`, `labels/`, `data.yaml`)
divided into train/val[/test] Splits; Lost and Unannotated images are left out. `--negatives`
(default 0.1) is the share of Negative samples in every Split; surplus ones are left out.
`--count N` uses about N images in total instead of all of them, picked at random by Source
group (so near the target rather than exactly on it), with the Negative ratio inside the N.
Frames from one video (per the Pool's `manifest.txt`) stay in one Split (ADR 0004). The output
folder must not exist or be empty. The seed and options are recorded in `jdas_structure.json`,
so the same Training set can be rebuilt.

## Inspect

```bash
jdas inspect runs/v1/weights/best.onnx ~/photos/unseen            # any folder of images
jdas inspect runs/v1/weights/best.onnx ~/yolo-training/training_set/images/test
jdas inspect runs/v1/weights/best.onnx ~/yolo-training/pool --min-confidence 0.4
```

Shows every image in the folder, subfolders included, with the model's Predictions: a solid
rectangle with the Label and confidence. `MODEL` is the ONNX export (`yolo export ... format=onnx`),
the same file another tool uses. Nothing in the folder is changed.

Drag the slider to set the Confidence threshold (start value `--min-confidence`, default 0.25);
Predictions below it disappear as you drag. Keys: `→`/`←` next/previous image, `+`/`-` move
the threshold by 0.05, hold `Space` to hide the Predictions, `B` show/hide
Manual Boxes, `M` mark/unmark the image, `Esc` close.

**Manual Boxes**, the Boxes you drew, are offered (button and `B`) when the folder has a
`jdas_metadata.json` in its root, or when its images have YOLO label files where Ultralytics
looks for them (`…/images/test/a.jpg` → `…/labels/test/a.txt`, named from the `data.yaml`
next to them). They are dashed, with the Label in italics below. The status line says whether
the image is annotated, a Negative sample, Unannotated, Incomplete or Lost. Inspect the test
Split rather than the Pool for an honest picture: the model has learned from the train images.

**Marked images** are printed on stdout when the window closes, one per line, relative to the
folder. For a Pool those are the names `annotate --redo` takes:

```bash
jdas annotate ~/yolo-training/pool --redo $(jdas inspect best.onnx ~/yolo-training/pool)
```

The model runs on each image the first time it is shown (about 0.1–0.3 s on a CPU) and the
result is kept in memory, so going back and moving the threshold are instant.

## Develop

```bash
uv run pytest
```
