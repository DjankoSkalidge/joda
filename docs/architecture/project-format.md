[Docs](../README.md) › Architecture › The Project folder

# The Project folder

Everything joda knows about a Project is in its folder (ADR 0010). This page lists what is in it,
which command writes each file, and what the main ones look like. The guides explain what the
contents mean; this page is for reading the files yourself or writing a tool that does.

```
cats/
├── joda_project.json        marks the folder as a Project
├── joda_log.jsonl           the Project log
├── joda_train_queue.json    the Train queue, while runs wait in it
├── class_maps/              the Class map of each run the Dashboard started with one
│   └── 004-yolo26m.json
├── pool/                    the Pool
│   ├── 0001.jpg, 0002.jpg, …
│   ├── joda_metadata.json   the Metadata file: Labels, Boxes, Attributes, the Test reserve
│   ├── manifest.txt         the Manifest: where each picture came from
│   └── joda_pool.lock       held while a command changes the Pool
└── runs/
    └── 001-yolo26m/         a Training run
        ├── joda_train.json  its record
        ├── joda_train.log   its output, when it ran without a terminal
        ├── joda_train.lock  held while it trains; joda_test.lock while it is tested or quantized
        ├── joda_progress.json  how far quantizing has got, while joda_test.lock is held
        ├── training_set/    the Training set it trained on
        │   ├── data.yaml
        │   ├── images/{train,val,test}/   hard links to the Pool's images
        │   ├── labels/{train,val,test}/
        │   └── joda_structure.json
        ├── weights/         the training tool's weights, and the ONNX export
        ├── predictions/val.json           the best weights' Predictions on val
        ├── tests/<date>-<fingerprint>/    the Training set of each later `joda test`
        └── models/{fp16,int8}/  a Quantized model: model.onnx, and joda_model.json with its scores
```

Files are JSON, written whole in one step (written beside their place and renamed over it), except
the Project log and the Manifest, which are appended to. Image names in the Pool are numbered
`0001.jpg`, `0002.png`, … and never reused.

## `joda_project.json`

Written by `init`. Its presence makes a folder a Project.

```json
{"version": 1, "created": "2026-12-15T00:13:38", "name": "Cats at home"}
```

`name` is set from the Dashboard (ADR 0039); without it the Project is shown by its folder's name.

## `pool/joda_metadata.json`, the Metadata file

Written by `init`, `annotate`, `add-to-pool`, `attribute`, `sort-boxes` and `reshuffle`, one at a
time (`joda_pool.lock`). It holds everything about the Pool's images except the pixels:

```json
{
  "version": 1,
  "labels": ["hand", "dog"],
  "attributes": {"hand": [{"name": "orientation", "choices": ["left", "right"]}]},
  "annotations": {
    "0001.jpg": {"checked": ["hand", "dog"],
                 "boxes": [{"label": "hand", "cx": 0.62, "cy": 0.75, "w": 0.04, "h": 0.05,
                            "attributes": {"orientation": "left"}}]},
    "0002.jpg": {"checked": ["hand", "dog"], "boxes": []}
  },
  "discarded": ["0007.jpg"],
  "test_reserve": {"fraction": 0.1, "background_ratio": "proportional",
                   "reserved": ["0002.jpg"], "not_reserved": ["0001.jpg"],
                   "draw": 1, "drawn": null, "earlier_draws": []}
}
```

- **`labels`**: the Label set. Its order fixes the class IDs a Training run trains with.
- **`annotations`**: per image, its Boxes and the Labels it was checked for. A Box is its Label and
  its centre, width and height as shares of the image (0 to 1), as YOLO has them, with a value per
  Attribute once set. An image with no Boxes is a Background image. An image checked for only some
  Labels is Incomplete (ADR 0034). An image not listed is Unannotated.
- **`discarded`**: images kept out of every Training set for good.
- **`test_reserve`**: which images are reserved for Test and which are not, decided once per image
  (ADR 0008); the share to reserve; and the current Reserve draw, with the earlier ones a
  Reshuffle replaced (ADR 0035, 0037).

A Metadata file of another version, or one that does not read as this shape, is refused before
anything is written.

## `pool/manifest.txt`, the Manifest

Appended to by `add-to-pool`, and started by `init --from`. A block per run:
its settings as `#` lines, then a picture and its source per line, separated by a tab. A video
frame's source ends in `@<seconds>`.

```
# joda-pool-manifest run 2026-11-16T14:39:22
# command: joda add-to-pool /media/Cars /home/you/projects/cars --count 300
# source: /media/Cars
# seed: 1234567
# options: --count 300 --types both --share-type equal --min-size 320 --filter-blur off --frame-gap 60 --max-frames-per-video 10
0001.jpg	/media/Cars/Garage/IMG_2041.jpg
0002.jpg	/media/Cars/Garage/trip.mp4@83.250
# written: 300 of 300
```

A `manifest.txt` whose first line does not start with `# joda-pool-manifest` is not a Manifest,
and `add-to-pool` refuses to add to its Pool.

## `joda_log.jsonl`, the Project log

One JSON object per line, appended when a command that changed the Project ends (ADR 0016, 0038):
`init`, `annotate`, `add-to-pool`, `sort-boxes`, `attribute`, `reshuffle`, a Training run starting
and ending, a run deleted from the Dashboard. Every line has `event`, `started`, `ended` and
`command`; the rest depends on the event.

```json
{"event": "init", "started": "2026-12-15T00:13:38", "ended": "2026-12-15T00:13:38", "command": "joda init /home/you/projects/table_tennis --example ping_pong", "example": "ping_pong", "images": 300, "annotated": 240}
```

A damaged line costs only that line: the others are still read.

## `runs/<run>/joda_train.json`, the run record

Written by `train` before training starts and after every step, and added to by `test`. It
holds:

- what was asked: `command`, `note`, `family`, `model`, `pretrained` (the weights file and its
  sha256), `settings`, `classes`, `without_folders`;
- what it trained on: `pool`, `training_set`, the Training set's seed, its `test_fingerprint`
  and `reserve_draw`;
- how it went: `date` (started), `ended`, `error`, `interrupted`, `trainer` and
  `trainer_version`, the ONNX export, and `metrics`: the test scores per Label, at the shared
  Confidence threshold and at each Label's own (ADR 0022, 0033);
- `tests`: each later `joda test` on the Test reserve as it was then (ADR 0023).

The Dashboard tells a run's state (running, finished, stopped, failed, crashed) from this record
and its lock.

## `training_set/`

A YOLO Training set any YOLO tool can read: `data.yaml` (without a `path:` line), and
`images/<split>/` with `labels/<split>/`. Its images are hard links to the Pool's, so it takes no
extra space and keeps the pixels the run was trained on. `joda_structure.json` records how it was
drawn: the seed, the options, the counts per Split, the Reserve draw, and `test_fingerprint`, a
hash of the test Split's images and Boxes. Runs with the same fingerprint were tested on the same
images.

## `joda_train_queue.json`, the Train queue

Written by `joda serve` while runs wait to be trained, and deleted when the queue is empty
(ADR 0052). Each entry is a Train request as the Dashboard sends it, with the run's name chosen
when it was queued:

```json
{"version": 1,
 "entries": [{"id": "3f2a9c1e", "name": "012-yolo26m", "queued": "2026-12-10T22:40:11", "refused": null,
              "request": {"family": "yolo", "note": "epochs 200", "options": {"epochs": 200}}}]}
```

## `class_maps/<run>.json`, a Class map

The classes a run trains on, each one Label's Boxes with some Attribute values (ADR 0051). The
Dashboard writes one for each run it starts with a map; `joda train --classes-file` reads it.

```json
{"hand_left":  {"label": "hand", "values": {"orientation": "left"}},
 "hand_right": {"label": "hand", "values": {"orientation": "right"}},
 "dog":        {"label": "dog"}}
```

## Lock files

`joda_pool.lock` in the Pool, and `joda_train.lock` and `joda_test.lock` in a run's folder. Each is
`flock`ed for as long as its command runs, and holds who holds it (pid, start time, command line)
for messages and the Dashboard. The operating system drops a `flock` when its process ends, so a
lock file left behind is harmless (ADR 0013, 0014). For the same reason `joda_progress.json`, which
`joda quantize` keeps next to `joda_test.lock`, is read only while that lock is held (ADR 0054).

## Outside the Project

- **The Weights cache**: pretrained weights by name, downloaded once and shared by every Project
  on the machine (ADR 0018): `$JODA_CACHE/weights`, else `$XDG_CACHE_HOME/joda/weights`, else
  `~/.cache/joda/weights`.
- **Browser storage**: the Dashboard keeps a few settings, such as the last Add to Pool's options,
  in the browser's local storage, never in the Project.
