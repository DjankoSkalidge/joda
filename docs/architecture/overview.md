[Docs](../README.md) › Architecture › Overview

# Architecture overview

joda is a Python command-line program with a browser Dashboard on top. Everything it knows lives
in files in the Project's folder; there is no database and no server that has to keep running.
Terms in capitals (Pool, Box, Training set, …) are defined in [GLOSSARY.md](../../GLOSSARY.md),
and the reasons behind each choice are in the [ADRs](../adr/README.md).

```mermaid
flowchart LR
    subgraph you[" "]
        terminal["terminal<br/><code>joda …</code>"]
        browser["browser<br/>Dashboard page"]
        device["phone / tablet<br/>annotate, Sort Boxes"]
    end
    cli["cli.py<br/>the commands"]
    serve["dashboard/<br/>FastAPI app<br/><code>joda serve</code>"]
    devsrv["device/, annotate_web/,<br/>sorting_web/<br/><code>--remote</code> servers"]
    core["the core<br/>Pool, Boxes, Training sets,<br/>Training runs, scoring"]
    sessions["sessions<br/>annotation, inspection,<br/>sorting"]
    tk["Tk windows"]
    trainers["trainers/<br/>side programs in<br/>their own uvx environment"]
    onnx["detector.py<br/>ONNX Runtime"]
    files[("Project folder<br/>JSON files, images,<br/>runs/")]

    terminal --> cli
    browser --> serve
    device --> devsrv
    serve -- "starts as <code>python -m joda</code>" --> cli
    serve --> sessions
    devsrv --> sessions
    cli --> sessions --> tk
    cli --> core
    sessions --> core
    core --> trainers
    core --> onnx
    core --> files
    serve -- reads --> files
```

## The pieces

**The commands** (`cli.py`). One `joda` command with a subcommand per step: `init`, `add-to-pool`,
`annotate`, `attribute`, `sort-boxes`, `train`, `test`, `quantize`, `reshuffle`, `inspect` and
`serve`. `cli.py` parses the options and hands them to the module that does the work. A
`JodaError` is the one kind of error shown to the user as it is; anything else is a bug.

**The core**, with no user interface in it:

| Module | What it does |
|---|---|
| `pool.py`, `box.py`, `attributes.py` | The Pool and its Metadata file: Labels, Boxes, Attributes, the Test reserve |
| `project.py`, `project_layout.py`, `project_log.py` | A Project folder, and its log of what changed it |
| `add_to_pool/`, `media.py`, `manifest.py` | Picking photos and video frames into a Pool, and recording where each came from |
| `dataset_import.py`, `examples/` | `init --from` a YOLO or COCO dataset; `init --example` |
| `structure.py`, `classes.py`, `source_folders.py` | Turning a Pool into a Training set for one run: the Splits, the classes, what is left out |
| `run_request.py` | What a Training run is asked to do, and its folder before it trains (ADR 0055) |
| `train.py`, `training_run.py` | A Training run: train, test, export, and the record it keeps |
| `evaluation.py`, `scoring.py`, `stored_predictions.py` | Scoring a model from its Predictions, the same way for every family |
| `reserve_test.py`, `reshuffle.py`, `quantize.py` | `joda test`, `joda reshuffle`, `joda quantize` |
| `detector.py`, `tiling.py`, `suggestions.py` | Running an ONNX model: for inspect, for tiles, for annotate's Suggestions |
| `lock.py`, `atomic.py` | Keeping files safe: locks, and writing a file in one step |

**Sessions** (`annotation.py`, `inspection.py`, `sorting.py`). Annotating, inspecting and sorting
Boxes are each a session object that knows the queue of images, what was drawn and what to save,
and nothing about how it is shown. Each one has three homes (ADR 0047): a Tk window on this
computer (`*_ui.py`), a page on a phone or tablet (`--remote`), and a panel over the Dashboard. All
three drive the same session, so they behave the same.

**Trainers** (`trainers/`). joda does not depend on PyTorch. A Trainer runs its training tool
(Ultralytics for YOLO and RT-DETR, rfdetr for RF-DETR) with `uvx`, in a cached environment of its
own. Inside it runs a small *side program* (`ultralytics_side.py`, `rfdetr_side.py`) that joda
never imports: it gets its arguments as a JSON file and writes its result as JSON. A Trainer only
trains, predicts and exports. joda scores the Predictions itself (`scoring.py`), so every family is
scored the same way (ADR 0007, 0031, 0032). Adding a family means a new Trainer and its side
program.

**Models at use time** (`detector.py`). `inspect`, Suggestions and `quantize` run the ONNX export
on ONNX Runtime, in joda's own process, without the training tool (ADR 0006).

**The Dashboard** (`dashboard/`). `joda serve` runs a FastAPI app on `127.0.0.1` for one Project.
Its JSON API reads the Project's files on every request (`reading.py`) and stores nothing of its
own, except the Training runs it creates: the Train queue is the runs that wait to be started, and only
their order is in the server's memory (ADR 0012, 0052, 0055). A command started from the Dashboard runs as its
own `python -m joda …` process, exactly as from a terminal, so it behaves the same and outlives the
server (ADR 0015). Annotating, inspecting and sorting on this computer are held by the server
itself and shown over the page (ADR 0041, 0047). The page is a React app built from `frontend/` and
served from `dashboard/static/`. The link `joda serve` prints signs in with a one-time token, and a
request that changes something must come from the page itself.

**The device servers** (`device/`, `annotate_web/`, `sorting_web/`). `annotate --remote` and
`sort-boxes --remote` serve one session to one phone or tablet on the home network, signed in by a
link or QR code (ADR 0036).

## Rules the code keeps

- **The files are the truth.** Every command reads the Project's files when it starts and writes
  them when something changes. The Dashboard shows what is on disk, not a copy of it.
- **One command changes a Pool at a time** (ADR 0014). `init`, `annotate`, `add-to-pool`,
  `attribute`, `sort-boxes` and `reshuffle` hold `joda_pool.lock`; a Training run holds its own
  lock while it trains or is tested. The locks are `flock`s, so a crashed command never leaves one
  behind (ADR 0013).
- **A file is replaced in one step** (`atomic.py`): written next to its place, then renamed over
  it, so a crash never leaves half a file.
- **The Test reserve is decided once per image** (ADR 0008). The first time an image is saved it
  is reserved for Test or not, for good, until a Reshuffle draws a new reserve (ADR 0035). Every
  run is tested on the same images, so their scores compare.
- **A Training run keeps what it trained on.** Its Training set is hard links to the Pool's images
  with their label files, and its record holds the settings, the seed and a fingerprint of the
  test Split. A run can always be tested again, inspected, or compared.
- **The main files carry a format version** (ADR 0043): `joda_project.json` and the Metadata
  file. A version joda does not know is refused, not guessed at.

How the files themselves look: [The Project folder](project-format.md).
