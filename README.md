# JODA

**J Object Detection Application**. Data annotation and structuring: from your own photos and videos
to a Training set for an object-detection model.

Domain terms are defined in [GLOSSARY.md](GLOSSARY.md); design decisions in [docs/adr](docs/adr).
The workflow: **init** a Project → **add-to-pool** → **annotate** → **train** a model on the Pool
(each Training run builds its own Training set) → **inspect** what it finds.
[training101.md](training101.md) walks through the whole way.

## Install

```bash
./install.sh          # uv sync + links `joda` into ~/.local/bin (override with PREFIX=...)
```

`add-to-pool` needs `ffmpeg` to read video frames; without it, videos are skipped.
`inspect` needs ONNX Runtime, an optional extra: install with `./install.sh --extra inspect`, and
pass `--extra inspect` again on every later run, or `uv sync` removes it (ADR 0006).
`serve` needs FastAPI and uvicorn, the `dashboard` extra: `./install.sh --extra dashboard`
(both at once: `./install.sh --extra inspect --extra dashboard`).
`quantize` needs onnx and ONNX Runtime, the `quantize` extra: `./install.sh --extra quantize`.

## Start a Project

```bash
joda init ~/projects/cats --labels cat,dog                      # a new Project
joda init ~/projects/cats --labels cat,dog --reserve-backgrounds 0.3   # most pictures it will meet are empty
joda init ~/yolo-training                                       # adopt the pool/ already in this folder
```

A Project is one folder holding a Pool and the Training runs made from it (ADR 0010):

```
cats/
├── joda_project.json   marks the folder as a Project (a version, a date, and its name if set)
├── pool/               the Pool: images, joda_metadata.json, manifest.txt
├── runs/               Training runs: 001-yolo26m/, 002-…
├── class_maps/         the Class map of each run the Dashboard started with one (ADR 0051)
└── joda_train_queue.json   the Dashboard's Train queue, while runs wait in it (ADR 0052)
```

`init` is the only way to start a Pool: `annotate` and `add-to-pool` refuse a folder without a
`joda_metadata.json` and point here. Every command that takes a Pool also takes its Project
folder (except `inspect`), so `joda annotate ~/projects/cats` annotates `~/projects/cats/pool`.

| Option | Effect |
|---|---|
| `--labels a,b` | The Label set; its order fixes the class IDs. Required for a new Pool; more can be added later with `annotate --labels` |
| `--reserve F` | The share of images with Boxes reserved for Test (default 0.1) |
| `--reserve-backgrounds R` | By default (`proportional`) the Test reserve takes the same share of the Background images as `--reserve` does of the images with Boxes, so it holds the Pool's own mix (ADR 0037). A share R instead makes the reserve itself hold R Background images, and is enforced: set it to the share of empty pictures the model will meet in use, so its test scores count false alarms fairly |

The reserve settings only affect images not yet decided, so they can only be chosen before the
first image is annotated, or later with `joda reshuffle`, which draws a new reserve. **Adopting:** on a folder that already holds a `pool/`, init keeps that
Pool as it is (its Label set too; `--labels`, if given, must match it), adds `joda_project.json`
and a `runs/` if there is none, and changes nothing else: an old `runs/` or Training set next to
it stays where it is. A `pool/` that was never annotated needs `--labels`.

### From an existing dataset

```bash
joda init ~/projects/cats --from ~/datasets/cats-yolo            # copies the images
joda init ~/projects/cats --from ~/datasets/cats-yolo --hardlink # links them: no extra space
```

`--from FOLDER` fills the new Pool from a YOLO or COCO dataset made elsewhere. FOLDER itself is
never changed (ADR 0040).

- **YOLO**: every image under FOLDER is imported, with its label file found as Ultralytics finds it,
  so the usual layouts all work: `images/<split>/` and `labels/<split>/`, `<split>/images/` and
  `<split>/labels/` (Roboflow), and labels beside their images. Labels come from `data.yaml`,
  `classes.txt` or `obj.names`; without any of those, `--labels` names the class IDs 0, 1, ... in
  order. An image with a label file is annotated (an empty file: a Background image); **one without is
  Unannotated**, for `joda annotate`.
- **COCO**: every `.json` with `images` and `categories` is read, one Split each (from its name, such
  as `instances_val2017.json`, or its folder). Its images are found beside it, in an `images/` folder,
  in a folder named after it (`train2017/`), or by name. A listed image with no annotations is a
  Background image; crowd annotations are left out. Boxes measured on the stored pixels of an image
  with an EXIF rotation are turned with it.
- **Labels**: `--labels` picks some of the dataset's, in the order that fixes joda's class IDs.
- **A polygon** (segmentation) becomes the Box around it. A Box reaching past its image is cut to it.
- **The Test reserve** is the dataset's `test` Split, and its share stays the one for images annotated
  later (unless `--reserve` is given). `--draw-reserve` draws a new one instead; a dataset without a
  `test` Split always gets a drawn one.
- Images are numbered `0001.jpg`, `0002.png`, ... in their own format, made upright where an EXIF tag
  says so, and listed in the Manifest with their source, so `add-to-pool` never picks them again.

| Option | Effect |
|---|---|
| `--from FOLDER` | The dataset to start from |
| `--format auto\|yolo\|coco` | Its format (default: told from its files) |
| `--hardlink` | Hard-link the images instead of copying them; where that cannot be done (another filesystem), they are copied |
| `--draw-reserve` | Draw a new Test reserve instead of using the dataset's `test` Split |

### From an example

```bash
joda init ~/projects/food --example pizza_hotdog                          # 300 pictures, 240 annotated
joda init ~/projects/food --example pizza_hotdog --images 50 --seed 1     # smaller, and the same every time
joda init ~/projects/table_tennis --example ping_pong
joda init ~/projects/street --example cars_bikes
```

`--example NAME` fills the new Pool with pictures joda draws itself, to try the whole cycle without
photos of your own (ADR 0049). There are three:

| Example | Draws | Label set |
|---|---|---|
| `pizza_hotdog` | pizzas and hotdogs on a table, seen from above | `hotdog,pizza` |
| `ping_pong` | red and black paddles, round and six-sided, and white and orange balls, on a ping pong table seen from above | `ball,paddle` |
| `cars_bikes` | cars (saloons, hatchbacks, vans) and bicycles in a street, seen from the side, smaller farther away | `bike,car` |

Most pictures are saved with their exact Ground Truth (about a
tenth hold neither Label: Background images); the rest are Unannotated, for `joda annotate`. The Test
reserve is drawn for the annotated ones.

| Option | Effect |
|---|---|
| `--example NAME` | The Example to draw: `pizza_hotdog`, `ping_pong` or `cars_bikes` |
| `--images N` | How many pictures (default 300) |
| `--annotated N` | How many of them are annotated (default 80% of `--images`) |
| `--seed N` | The same seed draws the same Project |

A new Example is a class with a `name`, its `labels`, a `description` and `draw(rng)`, which returns
a picture and its Boxes; see `src/joda/examples/`.

## Add to a Pool

Picks a random selection of images and video frames from your Source Media (subfolders
included) and adds them to a Pool as numbered JPEGs, ready to annotate.

```bash
joda add-to-pool ~/media/Cars ~/projects/cars --count 500
joda add-to-pool ~/media/Cars ~/projects/cars --count 200 --filter-blur   # add more later
joda add-to-pool ~/media/Cars/odd_one.jpg ~/projects/cars --count 1      # one file, as it is
```

`SOURCE` is a folder, or one photo or video (a video gives `--count` frames).

| Option | Effect |
|---|---|
| `POOL` | The Pool, or its Project; started with `joda init`. A folder without a `joda_metadata.json` is refused |
| `--count N` | Add at most N pictures (required); fewer when the Source Media runs out, with a warning |
| `--types TYPE` | `images`, `videos` (frames only) or `both` (default) |
| `--share-type TYPE` | How the picks are divided among folders, see below (default `equal`) |
| `--seed N` | Repeat an earlier selection; without it a new seed is chosen and written to the Manifest |
| `--min-size N` | Skip images and videos whose shorter side is under N px (default 320, half of YOLO's 640 training size) |
| `--filter-blur [N]` | Skip blurry pictures, see below; N defaults to 50 |
| `--frame-gap SECONDS` | Frames of one video lie at least this far apart (default 60), see below |
| `--max-frames-per-video N` | One video gives at most N frames, counting earlier runs (default 10) |
| `--ignore PATTERN` | A filename or glob pattern never to pick, e.g. `car.png` or `'IMG_*'`; case-insensitive; repeat for more |
| `--ignore-folder PATTERN` | Skip every folder whose name matches the glob pattern, at any depth, with everything inside it, e.g. `'screens*'`; case-insensitive; repeat for more |
| `--recorded-source TEXT` | For a single-file `SOURCE` that will not stay where it is: record TEXT as its source in the Manifest instead of its path; the Dashboard's uploads use `upload:<name>` (ADR 0019) |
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
  length. Only when every item has been used do videos give more frames, at least `--frame-gap`
  seconds apart (60) and at most `--max-frames-per-video` (10) in all, counting earlier runs
  (ADR 0030). So a clip under 75 s gives one frame, a 10-minute video about 6, and one of 20
  minutes or more 10.
- Skipped, and replaced by another pick from the same folder: unreadable files, images and videos
  under `--min-size`, videos of fewer than 5 frames, and pictures that are too dark (mean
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
# joda-pool-manifest run 2026-11-16T14:39:22
# command: joda add-to-pool /media/Cars /home/you/yolo-training/pool --count 300
# source: /media/Cars
# seed: 1234567
# options: --count 300 --types both --share-type equal --min-size 320 --filter-blur off --frame-gap 60 --max-frames-per-video 10
0001.jpg	/media/Cars/Garage/IMG_2041.jpg
0002.jpg	/media/Cars/Garage/trip.mp4@83.250
...
# written: 300 of 300
```

Picture and source are separated by a tab. `@83.250` is the moment, in seconds, a video frame was
taken from. The first line must start with `# joda-pool-manifest`: a `manifest.txt` that does not
is not a Manifest, and add-to-pool refuses to add to its Pool. Older Manifests begin with
`# dataset-picker`, the tool's name before it moved here from another tool; change that first line by
hand to keep using them. Adding again never picks a source listed in the
Manifest: no image twice, and no second frame from a video until fresh Source Media runs out. A
Pool without a Manifest (e.g. filled by hand) gets one, with a warning that its existing images
have no recorded source.

## Annotate

```bash
joda annotate ~/projects/cats                         # the Project's Pool, with its Label set
joda annotate ~/projects/cats --labels cat,dog,bird   # add a Label: the full set, new ones at the end
joda annotate ~/projects/cats --redo 0007.jpg         # re-open specific images for editing
joda annotate ~/projects/cats --only-labels dog       # check the images for dog only
joda annotate ~/projects/cats --suggest-from ~/projects/cats/runs/003-yolo26m/weights/best.onnx
```

Drag to draw a Box with the selected Label. Keys: `1`–`9` select a label, `Enter` or `Space` Save & Next,
`S` Skip (image returns next session), `D` Discard (keeps the image out of every Training set for
good), `←` Previous (back to the image before in this session, to change it and save again),
`Ctrl+Z` undo; right-click deletes a Box. Everything is stored in `joda_metadata.json`
in the Pool.

**The Test reserve:** the first time an image is saved, it is also reserved for Test or not, for
good (ADR 0008). About 1 in 10 images with Boxes is reserved, plus Background images so that about
1 in 10 of the reserve is one (both shares are chosen with `joda init`). Reserved images only ever
go into the test Split, so every Training run is tested on the same images, until you reshuffle
it (see Reshuffle the Test reserve). A Pool from before the
Test reserve may hold annotated images that are not decided yet: annotate decides them when it
starts, and says how many.

**Adding a Label later:** pass the full set with the new Label at the end, e.g.
`joda annotate ~/projects/cats --labels cat,dog`. Every image annotated before is now
*Incomplete* (not yet checked for `dog`) and comes back in the queue, with its Boxes shown, the
new Label preselected and `check: dog` in the status line. Save & Next marks it checked for every
Label. You can stop and resume as usual; `train` leaves Incomplete images out until then.

**Annotating for some Labels only:** `--only-labels dog` checks the images for those Labels only
(ADR 0034). It shows every image not yet checked for one of them, Unannotated ones included. Only
their keys are shown, at their own numbers and colours, and the status line says `checking: dog`.
Boxes of other Labels are drawn dashed and locked: they cannot be selected or deleted, and are
kept as they are. Save & Next adds these Labels to the image's Checked Labels and leaves the
others as they were, so the image stays Incomplete until every Label is checked; `train
--only-labels dog` can train on it meanwhile. With `--labels`, a new Label can be added and checked
on its own: `--labels cat,dog,bird --only-labels bird`. An image's first save decides the Test
reserve as always, by whether it has any Box then, of any Label. On the Dashboard, Annotate opens
a dialog to choose the Labels, and the Pool's Annotations show per Label how many annotated images
are still to check.

**Suggestions:** `--suggest-from` names a Training run's ONNX model, and each image starts with
the Boxes it draws (ADR 0045), dotted and tagged `?`. Delete the wrong ones, draw the missing
ones; Save & Next saves the rest as they are. Each Label is suggested at its own Confidence
threshold, where its F1 on val was best (ADR 0033), or at the run's shared one when it has none;
a model of no tested run is refused. Suggestions are only made for Labels the image has not been
checked for yet, so going back, or `--redo`, never brings a deleted one back. The Project log
records the run and how many Suggestions were kept.

> Images with an EXIF rotation tag are rewritten upright (JPEG quality 95) when saved or
> discarded, so Box coordinates always match the pixels on disk (ADR 0003).

### On a phone, tablet or another computer (experimental)

```bash
joda annotate ~/projects/cats --remote                    # prints a link and a QR code
joda annotate ~/projects/cats --remote --only-labels dog  # every other option works too
joda annotate ~/projects/cats --remote --host 192.168.1.20 --port 8360
```

Instead of a window, `--remote` serves the session as a web page to a device on the same network
(ADR 0036). Scan the QR code with the device's camera, or type the link into its browser. The
session runs on this computer as usual: same queue, same lock on the Pool, same Project log. The
page draws Boxes itself and only talks to joda on Save & Next, Skip, Discard and Back, so drawing
never waits for the Wi-Fi.

- **Touch:** draw with the Pencil, or hold a finger still for a moment and then drag. Swipe left
  for Save & Next, right for Back, up for Skip, down for Discard. Tap a Box to select it, then drag
  its middle to move it, a corner to resize it, or tap a Label to change its Label. Pinch or
  double-tap to zoom.
- **Mouse and keys:** as in the window, plus Ctrl + scroll or `+`/`-` to zoom, `0` for the whole image.
- **Finish** on the page, or Ctrl+C here, ends the session, as closing the window does.
- **One device at a time:** opening the link on a second device moves the session there, and
  the first one can take it back ("Use it here").
- **On the Dashboard:** switch on *Annotate on a phone or tablet* in Annotate's dialog. The QR code shows
  under the hexagons, with Stop. Switched off, annotate opens right over the Dashboard, the same
  page with the Dashboard's sign-in; it holds the Pool until you Close it or leave the page, and
  needs no display (ADR 0047). Tick *Prefer Tk windows* under Project details, and annotate,
  inspect and Sort Boxes open in their window on this computer instead, as from the terminal; the
  choice is kept in that browser.

It listens on this computer's address on the home network (or `--host`), never on every address,
and refuses public ones. Only the printed link signs in. It is plain HTTP, so anyone who can see
the Wi-Fi's traffic could see the link and the images: use it on your own network. A firewall may
need port 8360 opened. It needs the `dashboard` extras, and the page built (`npm run build`).

### Attributes and Sort Boxes

```bash
joda attribute add ~/projects/hands --label hand --name orientation --choices left,right
joda attribute add ~/projects/hands --label hand --name maturity --choices baby,kid,adult
joda sort-boxes ~/projects/hands --label hand --attribute orientation           # sort in a window
joda sort-boxes ~/projects/hands --label hand --attribute orientation --remote  # on a phone or tablet
```

An Attribute is a question a Label's Boxes answer with one of 2 to 6 Choices (ADR 0050): a `hand`
has an `orientation`, left or right, and a `maturity`, baby, kid or adult. A Box keeps its Label
and carries a value per Attribute, or none yet: unset. Sort Boxes sets one Attribute on the
Label's unset Boxes, a Box at a time: each is shown on its whole image and in a crop around it,
with its other values; press its Choice's number or button, or Skip it, Delete it (not a hand at
all) or go Back. Every decision is saved at once, so sorting can take several sessions.

- **Changing them:** `joda attribute rename`, `add-choice`, `rename-choice`, `remove-choice` and
  `delete`, with `--label`, `--name` and `--choice`/`--to` as needed. Removing a Choice unsets it
  on its Boxes, and deleting an Attribute takes its values off every Box; both ask first, with
  how many Boxes lose a value (`-y` answers yes).
- **Annotate** keeps a Box's values when it is moved or resized, drops them when its Label changes,
  and shows them read-only. New Boxes start unset. An unset value never makes an image Incomplete.
- **Training by one:** `joda train ... --classes hand:orientation` makes each Choice a class of its
  own (`hand_left`, `hand_right`); see *Train*.
- **Training by several:** `joda train ... --classes-file map.json` trains on the classes a Class
  map names (ADR 0051): each one Label's Boxes with the values you give it, in the map's order.
  A value is a Choice, or a list of Choices the class takes any of (`["ferrari", "lamborghini"]`).
  Only the Labels it names are trained on, and every Box of them must be in exactly one class:

  ```json
  {"hand_left_adult":  {"label": "hand", "values": {"orientation": "left", "maturity": "adult"}},
   "hand_right_adult": {"label": "hand", "values": {"orientation": "right", "maturity": "adult"}},
   "hand_young":       {"label": "hand", "values": {"maturity": ["baby", "kid"]}},
   "dog":              {"label": "dog"}}
  ```

  In the Train dialog, *custom classes…* under a Label builds the map: a row per class, with its
  name and the Choices it takes per Attribute (none ticked: *any*), and the Boxes each holds. Boxes in no class are
  listed, each with a button that adds a class for them; training waits until there are none.
- **On the Dashboard:** *Add Attribute* in the Annotations panel adds one and can start sorting at
  once; under each Label a bar per Attribute counts its Choices and unset Boxes, and clicking it
  edits the Attribute. While any value is unset, *Sort Boxes* loops on the Annotations hexagon.
  Boxes are sorted right over the Dashboard (it holds the Pool until you Close, or leave the page),
  or, with *Sort on a phone or tablet*, on a device by QR code, as annotate is (ADR 0047).

`split-label` is gone: a Pool with a Label split still in progress is refused. Finish or cancel it
with the joda version that started it first.

## Train

```bash
joda train yolo ~/projects/cats -y                  # runs go to ~/projects/cats/runs/001-yolo26m, 002-...
joda train yolo ~/projects/cats --note "more night photos" --backgrounds 0.2
joda train yolo ~/projects/cats --count 300 -y      # 300 train and val images, e.g. for a quick test run
joda train rt-detr ~/elsewhere/training_set --name detr-first-try   # a Training set made elsewhere
joda train rf-detr ~/projects/cats --model rf-detr-small --epochs 50
```

Trains a model on a Pool, tests the best epoch's model (its best weights) and exports it to ONNX
for `joda inspect` (and, for YOLO and RT-DETR, another tool). A training tool does the
work: Ultralytics for YOLO and RT-DETR, Roboflow's rfdetr (pinned to one release) for RF-DETR.
Each runs through `uvx` in an environment of its own, so PyTorch is never part of joda
(ADR 0007, 0031), but `uv` must be installed. Its training output is shown as it runs.

| Argument | Effect |
|---|---|
| `FAMILY` | `yolo` (default model `yolo26m`), `rt-detr` (default `rtdetr-l`) or `rf-detr` (default `rf-detr-medium`; also `rf-detr-nano`, `-small`, `-large-2026`, the sizes with an Apache 2.0 licence) |
| `FOLDER` | The Pool or its Project; or a YOLO Training set made elsewhere (`data.yaml`, `images/`, `labels/`) |
| `RUNS` | Where Training runs go (default: `runs` next to `FOLDER`) |
| `--model MODEL` | Another model of the family, e.g. `yolo26s`, or a run's `.pt` file (RF-DETR: `.pth`) to continue from. A model name is downloaded once into the Weights cache, `~/.cache/joda/weights/` (or `$JODA_CACHE/weights`), which every Project shares; each run records the file's path and sha256 |
| `--name NAME` | The Training run's folder (default: numbered on from the highest numbered run, e.g. `008-yolo26m`); an existing one is refused |
| `--note TEXT` | Why this run is made, e.g. `"fixed loose Boxes"`; kept in `joda_train.json` |
| `-y`, `--yes` | Answer yes to every question |
| `--val F` | Pool only: the share of images not reserved for Test that go to val (default 0.2) |
| `--backgrounds R` | Pool only: the share of Background images in train and val (default 0.1); surplus ones are left out |
| `--count N` | Pool only: use N images for train and val instead of all of them, with the Background ratio inside the N |
| `--seed S` | Pool only: seed for drawing train and val (default: random, recorded) |
| `--only-labels LABELS` | Pool only: train on these Labels only, e.g. `pigeon,sparrow`. Boxes of other Labels are left out, so an image with only those is a Background image, and an image only needs to be checked for these Labels. Class IDs follow the Label set's order. Scores compare only with runs on the same Labels (ADR 0017) |
| `--classes LABEL:ATTRIBUTE` | Pool only: train these Labels by an Attribute, comma-separated, e.g. `hand:orientation`: each Choice is a class of its own (`hand_left`, `hand_right`), in the Label's place. Refused while any Box of the Label has it unset. The run records its classes; `joda test`, inspect and `--suggest-from` read the Pool's Boxes as them; `--suggest-from` such a run suggests plain `hand` Boxes, leaving orientation for Sort Boxes. Each class has its own scores and threshold. A run whose Choice was renamed or removed since keeps its scores, but cannot be tested again (ADR 0050) |
| `--classes-file MAP.json` | Pool only: train on the classes a Class map names, in its order, each a Label's Boxes with some values (see *Attributes*). Only the Labels it names are trained on; refused while a Box of them is in no class, and with `--classes` or `--only-labels`. The Dashboard keeps the map of each run it starts in `class_maps/` in the Project (ADR 0051) |
| `--without-folders FOLDERS` | Pool only: leave out the pictures picked from these Source folders (as add-to-pool recorded them in the Manifest), comma-separated, with everything under them; `by-hand` names the pictures added by hand or dropped on the Dashboard. Only train and val lose them: the test Split is still the whole Test reserve, so the scores compare with every run (ADR 0028) |

**From a Pool**, each Training run gets its own YOLO Training set in `training_set/` inside its
folder: the annotated images as hard links to the Pool's (so it takes no extra space and keeps
the exact pixels it was trained on; copies when the runs folder is on another disk), their label
files and a `data.yaml` without a `path:` line. Discarded, Unannotated and Incomplete images are left
out. The test Split is the Pool's whole Test reserve (see Annotate), never trimmed, so every
Training run is tested on the same images and the test Split only grows as the Pool does; train
and val are drawn afresh from the other images for each run. Frames from one video are divided
like any other image (ADR 0009). train only reads the Pool, and refuses while annotated images
are not decided for the Test reserve yet (run `joda annotate` once). A table of the Splits is
shown before training starts. The seed, options and a fingerprint of the test Split (its images
and their Boxes) are recorded in `training_set/joda_structure.json`. Test scores with the same
fingerprint are directly comparable; with a different one (usually, once the Pool has grown),
score the old model on the current test Split first.

The settings are `epochs=150 patience=30 imgsz=640 batch=0.85 cache=ram`, on the GPU when
`nvidia-smi` finds one (otherwise a warning, and the CPU). See training101.md for what they do.
RT-DETR also trains with `optimizer=AdamW lr0=0.0001 warmup_bias_lr=0.0`, since Ultralytics'
automatic choice is too high for it (ADR 0021). One run can change some of them, and the
optimizer and its learning rates (ADR 0024, 0026):

```bash
joda train rt-detr ~/projects/cats --epochs 200 --patience 50 --imgsz 960 --batch 8
joda train yolo ~/projects/cats --optimizer AdamW --lr0 0.001 --lrf 0.05 --weight-decay 0.001
```

| Option | Default | |
|---|---|---|
| `--epochs N`, `--patience N` | 150, 30 | Train at most N epochs; stop early after N without improving on val |
| `--imgsz PIXELS` | 640 | A multiple of 32. The run is tested and exported at that size too, and so is every later `joda test` of it |
| `--batch B` | 0.85 | A number of images, or below 1 the share of GPU memory to fill |
| `--optimizer` | `auto` (RT-DETR: `AdamW`) | `auto`, `SGD`, `AdamW` or `Adam`. `auto` picks one and its learning rate itself, from the Pool's size |
| `--lr0 LR` | picked by `auto` (RT-DETR: 0.0001) | The starting learning rate. Refused with `--optimizer auto`, which would ignore it |
| `--lrf F` | 0.01 | The last epoch's learning rate, as a share of `lr0` |
| `--warmup-epochs E` | 3 | Epochs the learning rate climbs from near 0 to `lr0` over; a fraction too, 0 for none |
| `--weight-decay W` | 0.0005 | 0 to 0.1; more fights overfitting on a small Pool |

Naming `AdamW` or `Adam` also sets `warmup_bias_lr=0.0`, as `auto` does. The run's
`joda_train.json` records what it trained with. The rest stays fixed.

**RF-DETR** trains with settings of its own, not the ones above (ADR 0031), and takes only these
options; `--optimizer` and `--lrf` are refused, since rfdetr always trains with AdamW:

| Option | RF-DETR's default | |
|---|---|---|
| `--epochs N`, `--patience N` | 100, 20 | As above |
| `--imgsz PIXELS` | the model's own: nano 384, small 512, medium 576, large 704 | A multiple of 32 |
| `--batch B` | `auto` (4 on the CPU) | `auto` finds the most images that fit on the GPU; a number of images otherwise. Either way gradients are accumulated to about 16 images a step |
| `--lr0 LR` | 0.0001 | |
| `--warmup-epochs E` | 0 | |
| `--weight-decay W` | 0.0001 | |

It needs a val Split to choose its best weights. Its best weights are
`weights/checkpoint_best_total.pth` (`checkpoint_best_ema.pth` for a run that was stopped), its
epoch scores are in `weights/metrics.csv`, and its ONNX export is `weights/rfdetr-<size>.onnx`.
The checkpoints rfdetr keeps to resume from are deleted when training ends.

**Checked before training:** `data.yaml` exists, has `names` numbered from 0, lists `train:` and
`val:` folders with images, lists `test:` if `images/test` exists, and has no `path:` pointing
elsewhere; every label line reads `label x y width height` with a known label number. Images
without a label file are trained as Background images, with a warning.

**After training**, the best weights are scored on the test Split, or on val if there is none (which
flatters it: val picked the best epoch), and a table shows P, R, F1, mAP50 and mAP50-95 per Label.
P, R and F1 are measured at the Confidence threshold where F1 is best, which is shown and
recorded too; mAP does not depend on a threshold (ADR 0022). joda computes these scores itself
from the model's predictions, the same way for every family, rather than taking the training
tool's own (ADR 0032).

**Each Label also gets a Confidence threshold of its own** (ADR 0033): the one where that Label's
F1 is best on the val Split, so it is not chosen on the images it is measured on. Its P, R and F1
on test at that threshold are shown below the table and recorded beside the shared ones, as
`own` in each Label's row. For this the best weights' Predictions on val, down to confidence
0.01, are kept in `predictions/val.json` in the run's folder, made once and reused by every
later test; a later inference tool can choose its own thresholds from them too.
Then `Export best.pt to ONNX? [Y/n]` (or the best weights' own name); `-y` exports without asking, and without a terminal
nothing is exported. `Ctrl+C` stops training; if an epoch finished, the best model so far can
still be tested and exported. `kill PID` (SIGTERM) stops it too, keeping the best weights but skipping
the test and the export.

**One at a time:** while a run trains, tests and exports it holds `joda_train.lock` in its
folder, and a second `joda train` into the same runs folder is refused. Likewise `init`,
`annotate` and `add-to-pool` refuse a Pool another of them has open (`joda_pool.lock`). Both
need Linux or macOS and a local disk. Without a terminal (output to a file or another program),
`train` writes its output, the training tool's included, to `joda_train.log` in the run's folder.

Each Training run's folder holds the training tool's results (`weights/best.pt`, `results.png`, ...; for RF-DETR, see above),
`best.onnx` when exported, `joda_train.log` when there was no terminal, and `joda_train.json`: the
command, note, model, Pool, Training set and its seed and test Split fingerprint, settings,
the training tool's version, scores and ONNX path; `predictions/val.json` once tested; and
`models/<precision>/` for each Quantized model (see Quantize). It is written before training starts and updated
after every step, with when the run started (`date`) and ended (`ended`), and why it failed
(`error`), when it did.

## Test again

```bash
joda test ~/projects/cats 003-rtdetr-l 004-yolo26m   # these runs
joda test ~/projects/cats --all                      # every run with best weights
```

Scores each run's best weights again on the Project's current Test reserve, for the Labels that run
trained on (ADR 0023). The Test reserve grows as images are annotated, so runs trained at
different times were scored on different test Splits; testing them again on the current one
makes their scores comparable, and gives older runs their F1 and Confidence threshold
(ADR 0022). A run already tested on this Test reserve is skipped, unless that test still has
Ultralytics' own scores from before joda scored every run (ADR 0032), or no threshold per Label
yet (ADR 0033): `joda test --all` once makes every run's newest scores joda's, with each Label's
own threshold. A run whose Training set is gone gets no thresholds per Label, with a warning. Each test is added to the run's `joda_train.json` under `tests`,
and its Training set is kept in `tests/<date>-<fingerprint>/` in the run's folder; the run's own test stays as it was. The
Dashboard shows a run's newest test, lists the others, and inspect starts at the newest test's
threshold. It refuses while a run trains or is tested, since both use the GPU, and train
refuses while a run is tested. A run trained under an earlier Reserve draw, before a reshuffle,
is refused, and `--all` skips it and says so (see below).

## Quantize

```bash
joda quantize ~/projects/cats 004-yolo26m                    # FP16, the default
joda quantize ~/projects/cats 004-yolo26m --precision fp16
```

Makes a Quantized model of a run's ONNX export: a copy with its numbers stored at a lower
precision, smaller and faster where it runs (ADR 0048). FP16 halves the file and costs about
nothing in scores. It is made with ONNX Runtime's own converter, its input and output staying
FP32, into the run's `models/fp16/`: `model.onnx`, and `joda_model.json` with how it was made
and its scores. Making it again replaces it. It is scored once, as it is made, next to the export:
both run by ONNX Runtime and scored by joda on the run's own test Split, each Label at a threshold
of its own chosen on val, so the difference is only what quantizing cost, and the command prints
it. `joda inspect` and `annotate --suggest-from` take `models/fp16/model.onnx` and use its own
thresholds; `joda test` does not test it again. It refuses a run without an ONNX export or whose
Training set is gone, and, like `joda test`, waits while a run trains or is tested.

## Reshuffle the Test reserve

```bash
joda reshuffle ~/projects/cats                     # shows what it will draw, then asks
joda reshuffle ~/projects/cats --reserve 0.15 -y   # a bigger reserve, without asking
joda reshuffle ~/projects/cats --reserve-backgrounds proportional   # the Pool's own share of Background images
```

Draws a new Test reserve from the annotated images that are not reserved now, for when you have
looked at the old one too closely (inspecting its Mistakes, fixing its Boxes) to trust its scores
(ADR 0035). It takes exactly `--reserve` of the images with Boxes and the Background images
`--reserve-backgrounds` asks for, at random; both default to the Pool's current settings, which a
reshuffle is the one chance to change. With `--reserve-backgrounds proportional` it takes `--reserve`
of the Background images too, and images annotated later are reserved at that same share, however
few images with Boxes there are (ADR 0037). The old reserve goes to train and val. Images annotated
later are decided one by one, as always.

Each reshuffle starts a new *Reserve draw*. Every Training set and run records the draw it was made
under (`reserve_draw`; runs from before count as draw 1). A run from an earlier draw learned from
some of the images reserved now, so `joda test` no longer scores it, Compare runs on the Dashboard
flags it, and the Train Nudge says no model is trained on the new draw yet. Its own scores are
kept, and it can still be inspected, on the Test reserve as well.

Before anything changes, it shows how many images go into and out of the Test reserve, its
settings, any Label without a Box in the new reserve, and the runs `joda test` will no longer
score, and asks (Enter is no). It refuses a setting it cannot draw, naming the highest it can;
while a run trains or is tested; and while annotate or add-to-pool has the Pool open. The Metadata
file keeps every earlier draw, and the Project log records the reshuffle.

## Inspect

```bash
joda inspect runs/001-yolo26m/weights/best.onnx ~/photos/unseen            # any folder of images
joda inspect runs/001-yolo26m/weights/best.onnx runs/001-yolo26m/training_set/images/test   # as trained
joda inspect runs/001-yolo26m/weights/best.onnx ~/projects/cats/pool --test-reserve            # as it is now
joda inspect runs/001-yolo26m/weights/best.onnx ~/projects/cats/pool --min-confidence 0.4
joda inspect runs/001-yolo26m/weights/best.onnx ~/projects/cats/pool --status annotated background incomplete
joda inspect runs/001-yolo26m/weights/best.onnx ~/projects/cats/pool --mistakes   # only where the model is wrong
joda inspect runs/001-yolo26m/weights/best.onnx ~/projects/cats/pool --tiled      # also tiles, for small objects
```

Shows every image in the folder, subfolders included, with the model's Predictions: a solid
rectangle with the Label and confidence. `MODEL` is the ONNX export a Training run wrote into its
`weights/` (or `yolo export ... format=onnx`); YOLO, RT-DETR and RF-DETR exports all work, RF-DETR's
(`rfdetr-medium.onnx`, ...) read by the metadata rfdetr writes into them (ADR 0031). YOLO and RT-DETR
exports are the same files another tool uses. Nothing in the folder is changed.

`--status` shows only the Pool images with the given statuses, one or more of: `annotated`,
`background` (Background images), `incomplete`, `unannotated` and `discarded`. It needs a Pool (a folder
with `joda_metadata.json`) and is refused on any other folder. Put it after `MODEL` and `FOLDER`,
or argparse takes them for statuses.

`--test-reserve` shows only the Pool's Test reserve: the images a run on the model's Labels is
tested on, with their Ground Truth as it is in `joda_metadata.json` now, the same images and
Boxes `joda test` scores. A run's own `training_set/images/test` is the copy it was trained and
first tested with, and keeps the Boxes from then; after fixing Boxes, inspect with
`--test-reserve` to see the model against the fixed ones (ADR 0027). It needs a Pool.

Drag the slider to set the Confidence threshold (start value `--min-confidence`; by default where
the run's F1 was best when MODEL is a Training run's export, otherwise 0.25);
Predictions below it disappear as you drag. Keys: `→`/`←` next/previous image, `+`/`-` move
the threshold by 0.05, hold `Space` to hide the Predictions, `B` show/hide
Ground Truth, `W` only Mistakes on/off, `M` mark/unmark the image, `Esc` close.

**Ground Truth**, the Boxes you drew, is offered (button and `B`) when the folder has a
`joda_metadata.json` in its root, or when its images have YOLO label files where Ultralytics
looks for them (`…/images/test/a.jpg` → `…/labels/test/a.txt`, named from the `data.yaml`
next to them). Its Boxes are dashed, with the Label in italics below. The status line says whether
the image is annotated, a Background image, Unannotated, Incomplete or Discarded. Inspect the test
Split rather than the Pool for an honest picture: the model has learned from the train images.
In a Pool, images in the Test reserve carry a TEST RESERVE badge in the top-left corner.

**Mistakes** (`--mistakes`, or `W` in the window) shows only the annotated images and Background
images where the Predictions at the Confidence threshold disagree with the Ground Truth: a Ground Truth
Box no Prediction matches (missed), or a Prediction that matches no Ground Truth Box (extra). Only
the model's Labels count: in a Pool, an image is judged once it is checked for those, and Boxes of
other Labels (a run with `--only-labels`) are shown but never counted as missed. A
Prediction matches a Ground Truth Box with the same Label that it overlaps with an IoU of at least 0.5;
a wrong Label is one missed and one extra. Incomplete, Unannotated and Discarded images are never
judged. `→`/`←` then run the model ahead until they reach the next Mistake ("checking 212 /
1830…"; `Esc` stops there), and the status line says "2 missed · 1 extra". Moving the threshold
changes what counts from the next step on, never the image you are on. It needs Ground Truth, and
works with `--status`: `--status annotated incomplete --mistakes` judges the annotated ones (ADR 0025).

**Marked images** are printed on stdout when the window closes, one per line, relative to the
folder. For a Pool those are the names `annotate --redo` takes:

```bash
joda annotate ~/projects/cats --redo $(joda inspect best.onnx ~/projects/cats/pool)
```

Marked images are not kept anywhere else, so pass them on before the next Inspection.

**Continuing later:** when the window closes, inspect also prints where it stopped, on stderr so
it never mixes with the Marked images:

```
Stopped at 0412.jpg (412 of 1830); to continue: joda inspect best.onnx /home/you/projects/cats/pool --start-from 0412.jpg
```

`--start-from IMAGE` opens at that image; the images before it stay reachable with `←`. The
command has `--mistakes` when only Mistakes was on as the window closed. Nothing
is stored for this: the printed command is all a later session needs.

The model runs on each image the first time it is shown (about 0.1–0.3 s on a CPU) and the
result is kept in memory, so going back and moving the threshold are instant.

## Dashboard

```bash
joda serve ~/projects/cats             # opens http://127.0.0.1:8359/signin?token=... in the browser
joda serve ~/projects/cats --port 8400 --no-browser
```

When the port is taken (by another `joda serve`, say), it warns and tries the next one, until one
is free; the link it prints has the port it got. With `--dev-page` a taken port stays an error,
since the dev server passes requests on to one port only.

Shows a Project in the browser: its Pool (images by status, Boxes per Label, the Test reserve)
and its Training runs (running, finished, stopped, failed or crashed, with their scores and
epochs so far), and the Project log. It stores nothing of its own in the Project but the Train queue
(ADR 0012, 0052). **Edit
name** in Project details gives the Project a name to be shown by instead of its folder's; it is kept
as `name` in `joda_project.json`, and an empty name goes back to the folder's (ADR 0039).

`annotate` and `add-to-pool` append a line to the Project log, `joda_log.jsonl` in the Project's
folder, when they end: how many images a session annotated, Discarded or Skipped, which Labels it added,
and how many pictures add-to-pool added from where (ADR 0016). A session annotated or sorted over the
Dashboard logs the command that does the same from a terminal, with `"dashboard": true` (ADR 0047). `reshuffle` logs the new Reserve draw;
`train` logs a line when a run starts and one when it ends, with how it ended and its score; and deleting
a run from the Dashboard logs what the run was (ADR 0038). Pools outside a Project have none.

**Add to queue** in the Train dialog queues a run instead of starting it: `joda serve` starts the
queued runs one after the other, each when no other run trains or is tested, so a night's runs can be
set up before leaving (ADR 0052). A run's name is chosen when it is queued, and it trains on the Pool as
it is when it starts. A run refused then (the Pool changed since, say) stays in the queue with the
reason, and the next one starts. The queue is shown above the runs, to reorder, pause or resume. It is
kept in `joda_train_queue.json` and outlasts a restart, but comes back paused, as it does when a run is
stopped from the Dashboard. Runs start only while `joda serve` runs, and not while the machine sleeps.

Its API can also start commands: `add-to-pool`, `annotate --remote`, `sort-boxes --remote`, `train`,
`quantize` and `inspect` run as `joda` processes, exactly as from a terminal, and a running Training run can be
stopped, with or without testing. Annotating, inspecting and sorting Boxes by an Attribute on this
computer are held by `joda serve` itself and shown over the page, so they need no display (ADR 0041,
ADR 0047); only the folder dialog opens a window on this machine, and not when `joda serve` runs over SSH. The commands started
are remembered until `joda serve` stops (ADR 0015). `joda serve --api-docs` adds `/docs`, where
every endpoint can be tried; it loads Swagger UI from a CDN, so it is off by default.

One photo or video dropped on the Pool hexagon is uploaded and added as it
is, with `add-to-pool --count 1`; the Manifest records it as `upload:<name>`. One file at a time:
a folder is added with the **Add to Pool** dialog (ADR 0019). Like **Train** and **Annotate**, the
**Add to Pool** button opens a dialog: the folder and how many up front, every other option under
Advanced. It starts from the values of the last Add to Pool from this browser (kept in its local
storage), else from the newest add-to-pool in the Project log, which has only its folder and count.
**Export**, under the Models hexagon, opens a dialog to quantize a run's ONNX export (ADR 0048) and
then opens that run in the Models panel.

It listens on `127.0.0.1` only. The link it prints holds a token that is new every time; the
first visit swaps it for a cookie, and requests without it, or for another host name, are
refused, so other websites open in the browser cannot read the Project. A request that changes
something must also come from the Dashboard's own page (its `Origin`), as JSON with the header
`X-Joda: 1` (an upload sends the file as `application/octet-stream`, with the same header). A taken port is an error, not a reason to pick another.

## Develop

```bash
uv run pytest
uv run ruff check     # lint: settings in pyproject.toml
uv run mypy           # types, for src/joda; the *_side.py programs run elsewhere and are left out
```

All three pass; run them before a commit.

The Dashboard's page is a React + TypeScript app in `frontend/` (needs Node.js 20.19 or newer;
its tests, and so `./build_release.sh`, need 22.22 or newer).
To work on it, run the Vite dev server and `joda serve` side by side, and open the link
`joda serve` prints: the dev server passes the API on to it, and reloads the page on every save.

```bash
cd frontend && npm install && npm run dev        # http://127.0.0.1:5173, the page
joda serve ~/projects/cats --dev-page http://127.0.0.1:5173
```

`npm test` runs the page's tests (Vitest, in `frontend/src/**/*.test.ts(x)`): the logic that lives
only in the page, such as which test set Compare runs scores on, and what the add-to-pool and
Train forms send. They run against a fake API (`src/test/fakeApi.ts`), so no `joda serve` is
needed. `npm run typecheck` checks the page against the API. Its types are generated from
`frontend/openapi.json` before every dev, build and typecheck run. `./build_release.sh` builds
the page into `src/joda/dashboard/static/` and then the wheel, and refuses a wheel without it.

After changing the Dashboard's API models, regenerate the schema the front end's types come
from; a test fails until you do:

```bash
uv run python -m joda.dashboard.schema > frontend/openapi.json
uv run python -m joda.annotate_web.schema > frontend/openapi-annotate.json   # annotate --remote's page
uv run python -m joda.sorting_web.schema > frontend/openapi-sort_boxes.json      # sort-boxes --remote's page
```
