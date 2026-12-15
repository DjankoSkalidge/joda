"""The `joda` command."""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from joda.errors import JodaError
from joda.examples import EXAMPLES
from joda.project import ANNOTATED_SHARE, DEFAULT_EXAMPLE_IMAGES
from joda.inspect_setup import InspectOptions, InvalidOption, open_inspection
from joda.inspection import STATUSES, InspectionSession
from joda.pool import (
    DEFAULT_RESERVE_FRACTION,
    METADATA_FILENAME,
    PROPORTIONAL,
    BackgroundRatio,
    Pool,
    describe_background_ratio,
)
from joda.project_log import now as log_now
from joda.annotate_setup import AnnotateOptions, open_annotation
from joda.annotation import AnnotationSession, Summary, log_annotate
from joda.attribute_changes import ACTIONS
from joda.classes import parse_by, parse_class_map, read_class_map
from joda.sorting import SortSession, log_sort
from joda.structure import DEFAULT_BACKGROUND_RATIO, DEFAULT_VAL, SPLITS, Plan, plan_training_set
from joda.source_folders import BY_HAND
from joda.tiling import DEFAULT_OVERLAP, MAX_OVERLAP, MIN_OVERLAP
from joda.yolo_folder import DATA_YAML

if TYPE_CHECKING:
    from joda.detector import Detector
    from joda.trainers.base import Trainer

def _parse_background_ratio(value: str) -> BackgroundRatio:
    """--reserve-backgrounds: a share, or PROPORTIONAL (ADR 0037); the share's range is checked by the Pool."""
    if value == PROPORTIONAL:
        return PROPORTIONAL
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number or '{PROPORTIONAL}', got {value!r}") from None


def _parse_labels(value: str) -> list[str]:
    return [label.strip() for label in value.split(",")]


def _parse_folders(value: str) -> list[str]:
    """Source folders as typed: `by-hand` as it is, any other folder made absolute like add-to-pool's."""
    folders = [folder.strip() for folder in value.split(",") if folder.strip()]
    if not folders:
        raise argparse.ArgumentTypeError("needs one or more folders")
    return [f if f == BY_HAND else str(Path(f).expanduser().resolve()) for f in folders]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="joda", description="From your own photos and videos to a trained object-detection model."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser(
        "init",
        help="start a Project: a Pool to annotate and a folder for its Training runs",
        description=(
            "Make PROJECT a Project: pool/ (a new Pool with the Label set and Test reserve settings), "
            "runs/ (for Training runs) and joda_project.json. Starting a Project is the only way to "
            "start a Pool. When PROJECT already holds a pool/, that Pool is adopted as it is, and "
            "nothing else in PROJECT is changed."
        ),
    )
    init.add_argument("project", type=Path, help="a new or empty folder, or one holding a pool/ to adopt")
    init.add_argument(
        "--from", dest="source", type=Path, metavar="FOLDER",
        help="fill the new Pool from a dataset annotated elsewhere (YOLO or COCO): its images, copied, and "
        "their Boxes; a YOLO image without a label file is Unannotated, a polygon becomes the Box around "
        "it, and the dataset's test Split becomes the Test reserve (ADR 0040)",
    )
    init.add_argument(
        "--example", metavar="NAME", choices=sorted(EXAMPLES),
        help="fill the new Pool with drawn pictures to try joda on, most of them annotated: "
        + "; ".join(f"{name}: {example.description}" for name, example in sorted(EXAMPLES.items()))
        + " (ADR 0049)",
    )
    init.add_argument("--images", type=int, metavar="N",
                      help=f"with --example: how many pictures to draw (default {DEFAULT_EXAMPLE_IMAGES})")
    init.add_argument("--annotated", type=int, metavar="N",
                      help="with --example: how many of them are annotated; the rest are Unannotated, for "
                      f"'joda annotate' (default {ANNOTATED_SHARE * 100:.0f}%% of --images)")
    init.add_argument("--seed", type=int, help="with --example: the same seed draws the same Project")
    init.add_argument("--format", choices=["auto", "yolo", "coco"], default="auto",
                      help="the dataset's format, with --from (default: auto, told from its files)")
    init.add_argument("--hardlink", action="store_true",
                      help="with --from: hard-link the images instead of copying them (no extra space; the "
                      "dataset's files are never written to)")
    init.add_argument("--draw-reserve", action="store_true",
                      help="with --from: draw a new Test reserve instead of using the dataset's test Split")
    init.add_argument(
        "--labels", type=_parse_labels,
        help="the Label set, comma-separated, e.g. cat,dog; its order fixes the class IDs "
        "(required for a new Pool; an adopted one keeps its own)",
    )
    init.add_argument(
        "--reserve", type=float, metavar="F",
        help=f"the share of images with Boxes reserved for Test (default {DEFAULT_RESERVE_FRACTION:g}); "
        "only while no image is decided yet (later, 'joda reshuffle' draws a new reserve)",
    )
    init.add_argument(
        "--reserve-backgrounds", type=_parse_background_ratio, metavar="R",
        help="by default the Test reserve takes the same share of the Background images as --reserve takes of "
        f"the images with Boxes ('{PROPORTIONAL}'); a share R instead makes the reserve itself hold R Background "
        "images, enforced: set it to the share of empty pictures the model will meet in use",
    )

    annotate = sub.add_parser(
        "annotate",
        help="draw labelled boxes on a folder's images",
        description=(
            "Show each Unannotated image in FOLDER, a Pool made with 'joda init' (or its "
            "Project), and record its Boxes in joda_metadata.json. The first time an image is saved, "
            "it is also reserved for Test or not, for good (about 1 in 10); annotated images not "
            "decided yet are decided when annotate starts. Images with an EXIF rotation tag "
            "are rewritten upright when saved or discarded."
        ),
    )
    annotate.add_argument("folder", type=Path, help="the Pool, or its Project")
    annotate.add_argument(
        "--labels",
        type=_parse_labels,
        help="add Labels to the Pool's Label set: pass the full set with the new ones at the end, "
        "e.g. 'cat,dog,bird'; images annotated before become Incomplete",
    )
    annotate.add_argument(
        "--redo",
        nargs="+",
        metavar="IMAGE",
        help="re-open only these images (annotated, discarded or not) for editing",
    )
    annotate.add_argument(
        "--only-labels",
        type=_parse_labels,
        metavar="LABELS",
        help="check the images for these Labels only, e.g. 'dog': show the images not yet checked for one of "
        "them, lock the Boxes of other Labels, and leave an image Incomplete until every Label is checked "
        "(default: every Label)",
    )
    annotate.add_argument(
        "--suggest-from", type=Path, metavar="MODEL",
        help="start each image with Suggestions: the Boxes this Training run's ONNX model (weights/best.onnx) "
        "draws, each Label at its own Confidence threshold from the run's tests; Save & Next keeps the ones "
        "not deleted, and an image already checked for a Label gets none for it (ADR 0045)",
    )
    annotate.add_argument(
        "--remote", action="store_true",
        help="annotate on a phone, tablet or another computer on this network instead of in a window: "
        "prints a link and a QR code to open there (ADR 0036)",
    )
    annotate.add_argument(
        "--host", metavar="ADDRESS",
        help="--remote: listen on this address of this computer (default: its address on the network "
        "its internet goes through, e.g. 192.168.1.20)",
    )
    annotate.add_argument(
        "--port", type=int, metavar="PORT",
        help="--remote: the port to listen on; a taken one moves to the next free one (default 8360)",
    )

    _add_attribute(sub)
    _add_sort_boxes(sub)
    _add_add_to_pool(sub)
    _add_inspect(sub)
    _add_train(sub)
    _add_serve(sub)
    _add_test(sub)
    _add_quantize(sub)
    _add_reshuffle(sub)
    return parser


def _add_attribute(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser(
        "attribute",
        help="add, rename or delete an Attribute of a Label, or change its Choices",
        description=(
            "An Attribute is a named property of one Label's Boxes, with 2 to 6 Choices, such as hand's "
            "orientation: left or right. Add one, then set it on the Boxes with 'joda sort-boxes'; a Box drawn "
            "later starts unset. Renaming moves the values along; removing a Choice unsets the Boxes that had it, "
            "and deleting an Attribute takes its value off every Box, after asking (ADR 0050)."
        ),
    )
    parser.add_argument("action", choices=ACTIONS, help="what to change")
    parser.add_argument("folder", type=Path, help="the Pool, or its Project")
    parser.add_argument("--label", required=True, metavar="LABEL", help="the Label the Attribute belongs to")
    parser.add_argument("--name", required=True, metavar="NAME", help="the Attribute, e.g. 'orientation'")
    parser.add_argument("--choices", type=_parse_labels, default=[], metavar="CHOICES",
                        help="add: its Choices, 2 to 6, comma-separated, e.g. 'left,right'")
    parser.add_argument("--choice", metavar="CHOICE", help="add-choice, rename-choice, remove-choice: the Choice")
    parser.add_argument("--to", metavar="NAME", help="rename, rename-choice: the new name")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="remove-choice, delete: go ahead without asking")


def _add_sort_boxes(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser(
        "sort-boxes",
        help="set one Attribute on a Label's Boxes, a Box at a time",
        description=(
            "Show each Box of --label whose --attribute is unset, in a window, to be given one of its Choices "
            "(keys 1 to 6), skipped, or deleted. Every decision is saved at once; run it again to go on with the "
            "skipped ones and the Boxes drawn since (ADR 0050)."
        ),
    )
    parser.add_argument("folder", type=Path, help="the Pool, or its Project")
    parser.add_argument("--label", required=True, metavar="LABEL", help="the Label whose Boxes to sort")
    parser.add_argument("--attribute", required=True, metavar="NAME", help="the Attribute to set")
    parser.add_argument(
        "--remote", action="store_true",
        help="sort on a phone, tablet or another computer on this network instead of in a window: prints a "
        "link and a QR code to open there (as annotate --remote, ADR 0036)",
    )
    parser.add_argument(
        "--host", metavar="ADDRESS",
        help="--remote: listen on this address of this computer (default: its address on the network "
        "its internet goes through, e.g. 192.168.1.20)",
    )
    parser.add_argument(
        "--port", type=int, metavar="PORT",
        help="--remote: the port to listen on; a taken one moves to the next free one (default 8360)",
    )


def _add_serve(sub: argparse._SubParsersAction) -> None:
    serve = sub.add_parser(
        "serve",
        help="show a Project in the browser: its Pool and its Training runs",
        description=(
            "Serve the Dashboard for PROJECT on this machine only (127.0.0.1) and open it in the "
            "browser, until Ctrl+C. The link it prints holds a token that is new each time; other "
            "websites cannot reach the Dashboard without it. Needs the dashboard extra: "
            "./install.sh --extra dashboard"
        ),
    )
    serve.add_argument("project", type=Path, help="the Project, made with 'joda init'")
    serve.add_argument(
        "--port", type=int, default=8359,
        help="the port to listen on; when it is taken, the next free one after it (default: 8359)",
    )
    serve.add_argument("--no-browser", action="store_true", help="only print the link; do not open a browser")
    serve.add_argument(
        "--api-docs", action="store_true",
        help="also serve the API's interactive docs at /docs; they load Swagger UI from a CDN",
    )
    serve.add_argument(
        "--dev-page", metavar="URL",
        help="while working on the page: open it on the Vite dev server at URL (e.g. http://127.0.0.1:5173), "
        "which passes the API on to this server",
    )


def _add_reshuffle(sub: argparse._SubParsersAction) -> None:
    reshuffle = sub.add_parser(
        "reshuffle",
        help="draw a new Test reserve from the images not reserved now",
        description="Draw a new Test reserve for PROJECT's Pool, from the annotated images that are not reserved "
        "now: the share of images with Boxes --reserve asks for, and the Background images --reserve-backgrounds asks "
        "for, at random. The old reserve goes to train and val, and a new Reserve draw begins. Runs trained under an "
        "earlier draw learned from some of the new reserve's images, so 'joda test' no longer scores them; their "
        "own scores are kept, and they can still be inspected (ADR 0035). It shows what it will do and asks first. "
        "Refuses while a run trains or is tested, or another command has the Pool open.",
    )
    reshuffle.add_argument("project", type=Path, help="the Project, made with 'joda init'")
    reshuffle.add_argument(
        "--reserve", type=float, metavar="F",
        help="the share of images with Boxes to reserve for Test (default: the Pool's current one)",
    )
    reshuffle.add_argument(
        "--reserve-backgrounds", type=_parse_background_ratio, metavar="R",
        help="the share of Background images the new Test reserve holds, or "
        f"'{PROPORTIONAL}' for the same share of the Background images as --reserve takes of the images with "
        "Boxes, from now on (default: the Pool's current one)",
    )
    reshuffle.add_argument("-y", "--yes", action="store_true", help="reshuffle without asking")


def _add_test(sub: argparse._SubParsersAction) -> None:
    test = sub.add_parser(
        "test",
        help="score Training runs again on the current Test reserve",
        description="Test each RUN's best weights (best.pt, or RF-DETR's checkpoint) on the Project's current "
        "Test reserve, for the Labels the run trained on, and add the scores to its joda_train.json "
        "(under 'tests'; the run's own test is kept). "
        "The Test reserve grows as images are annotated, so runs trained at different times are scored on "
        "different test Splits; testing them again on the current one makes their scores comparable "
        "(ADR 0023). A run already tested on this Test reserve is skipped. A run trained under an earlier "
        "Reserve draw, before 'joda reshuffle', is refused, and skipped by --all: it learned from some of the "
        "images reserved now (ADR 0035). Refuses while a run trains or is tested: both use the GPU.",
    )
    test.add_argument("project", type=Path, help="the Project, made with 'joda init'")
    test.add_argument("runs", nargs="*", metavar="RUN",
                      help="the Training runs to test, by folder name (e.g. 003-rtdetr-l)")
    test.add_argument("--all", action="store_true", help="test every run that has best weights")


def _add_quantize(sub: argparse._SubParsersAction) -> None:
    from joda.quantize import PRECISIONS

    quantize = sub.add_parser(
        "quantize",
        help="make a smaller copy of a Training run's ONNX model, at a lower precision, and score it",
        description="Make a Quantized model of RUN's ONNX export (weights/best.onnx) at a lower precision, "
        "into the run's models/<precision>/ (model.onnx and joda_model.json), replacing one made before. "
        "It is scored once, next to the export, on the run's own test Split, each Label at a threshold "
        "of its own chosen on val; inspect and annotate --suggest-from use those thresholds for it. "
        "joda test does not test it again (ADR 0048). INT8 is for YOLO runs only, calibrated on 200 "
        "val images with the Detect head's decoding kept in FP32 (ADR 0054). Refuses while a run trains. "
        "Needs ONNX Runtime and onnx: ./install.sh --extra quantize",
    )
    quantize.add_argument("project", type=Path, help="the Project, made with 'joda init'")
    quantize.add_argument("run", help="the Training run, by folder name (e.g. 003-yolo26m)")
    quantize.add_argument("--precision", choices=PRECISIONS, default=PRECISIONS[0],
                          help=f"the precision to store the model's numbers in (default {PRECISIONS[0]}: "
                          "half the size, about the same scores; int8: a quarter, fastest on a CPU, "
                          "a little less accurate, YOLO runs only)")


def _add_train(sub: argparse._SubParsersAction) -> None:
    from joda.training_run import FAMILIES

    train = sub.add_parser(
        "train",
        help="train a model on a Pool or a Training set, test it and export it to ONNX",
        description="Train a model family on a Pool (or a YOLO Training set) with its training tool, "
        "Ultralytics or rfdetr (run through uvx, so PyTorch is not a joda dependency), then test the "
        "best model and offer to export it to ONNX.",
    )
    families = train.add_subparsers(dest="family", required=True, metavar="FAMILY")
    for family in FAMILIES.values():
        settings = " ".join(f"{key}={value}" for key, value in family.settings.items())
        if family.sizes:
            settings += ", imgsz the model's own (" + ", ".join(f"{m} {size}" for m, size in family.sizes) + ")"
        tool = "Ultralytics" if family.trainer == "ultralytics" else "Roboflow's rfdetr"
        parser = families.add_parser(
            family.name,
            help=f"train a model of the {family.title} family (default {family.default_model})",
            description=f"Train a model of the {family.title} family on FOLDER. FOLDER is a Pool "
            "(with joda_metadata.json): the run gets its own Training set, with the Pool's Test reserve "
            "as its test Split and the other annotated images divided into train and val. Or FOLDER is "
            f"a YOLO Training set made elsewhere (with data.yaml, images/ and labels/). It trains with {tool}, "
            "whose output is shown as it runs. Then the best weights are tested on the test Split (or val, if "
            f"there is none) and, after asking, exported to ONNX. Settings: {settings}; on the GPU if there is one.",
        )
        parser.add_argument("folder", type=Path, help="the Pool or its Project, or a Training set (with data.yaml)")
        parser.add_argument(
            "runs", type=Path, nargs="?",
            help="where Training runs go; each gets its own folder (default: 'runs' next to FOLDER)",
        )
        pool = parser.add_argument_group("when FOLDER is a Pool")
        pool.add_argument(
            "--val", type=float, metavar="F",
            help=f"fraction of the images not reserved for Test that go to val (default {DEFAULT_VAL:g})",
        )
        pool.add_argument(
            "--backgrounds", type=float, metavar="R",
            help=f"Background ratio in train and val, 0 to below 1 (default {DEFAULT_BACKGROUND_RATIO:g}; "
            "an explicit ratio that cannot be reached is an error)",
        )
        pool.add_argument(
            "--count", type=int, metavar="N",
            help="use N images for train and val, picked at random, with the Background ratio inside "
            "them; the test Split is always the whole Test reserve (default: every usable image)",
        )
        pool.add_argument("--seed", type=int, help="seed for train and val (default: random, recorded)")
        pool.add_argument(
            "--only-labels", type=_parse_labels, metavar="LABELS",
            help="train on these Labels only, comma-separated, e.g. pigeon,sparrow; Boxes of other Labels "
            "are left out, so an image with only those is a Background image, and images need only be "
            "checked for these (default: the whole Label set)",
        )
        pool.add_argument(
            "--classes", type=_parse_labels, metavar="LABEL:ATTRIBUTE",
            help="train these Labels by an Attribute, comma-separated, e.g. hand:orientation: each Choice is a "
            "class of its own (hand_left, hand_right), and every Box of the Label must have it set "
            "(default: each Label is one class; ADR 0050)",
        )
        class_map = pool.add_mutually_exclusive_group()
        class_map.add_argument(
            "--classes-file", type=Path, metavar="MAP.json",
            help="train on the classes this Class map names, in its order: each a Label's Boxes with some values, "
            'such as {"hand_left_adult": {"label": "hand", "values": {"orientation": "left", "maturity": '
            '"adult"}}}; a value may list several Choices, such as "maturity": ["baby", "kid"]. Only those '
            "Labels are trained on, and every Box of them must be in one class. Not with --classes or "
            "--only-labels (ADR 0051)",
        )
        class_map.add_argument(
            "--class-map", metavar="JSON",
            help="the Class map itself instead of a file that holds it; what the Dashboard starts a run with",
        )
        pool.add_argument(
            "--without-folders", type=_parse_folders, metavar="FOLDERS",
            help="leave out the pictures picked from these Source folders, comma-separated, with everything "
            f"under them; '{BY_HAND}' names the pictures added by hand. Only train and val lose them: the "
            "test Split is still the whole Test reserve (default: every Source folder)",
        )
        parser.add_argument(
            "--model", metavar="MODEL",
            help=f"a model name, such as {', '.join(family.models)} (downloaded once into the Weights "
            f"cache, ~/.cache/joda/weights, which every Project shares) or a {family.suffix} file to "
            f"continue from{', from a Training run of this family' if family.sizes else ''} "
            f"(default: {family.default_model})",
        )
        parser.add_argument(
            "--name", metavar="NAME",
            help="the Training run's folder name (default: numbered on from the last run, "
            f"e.g. 008-{family.default_model})",
        )
        parser.add_argument(
            "--note", metavar="TEXT",
            help="why this run is made, e.g. 'fixed loose Boxes'; kept in joda_train.json",
        )
        _add_train_options(parser, family)
        parser.add_argument("-y", "--yes", action="store_true", help="answer yes to every question")


def _add_train_options(parser: argparse.ArgumentParser, family) -> None:
    """--epochs, --lr0 and the rest: the settings one run of `family` may change, one flag per
    training_run.OPTIONS it takes (ADR 0024, 0026, 0031)."""
    from joda.training_run import family_options, option_default

    group = parser.add_argument_group("training settings", "change one of the settings above for this run only")
    for option in family_options(family):
        default = option_default(option.key, family.settings)
        if option.key == "imgsz" and family.sizes:
            default = "the model's own"
        group.add_argument(
            f"--{option.key.replace('_', '-')}", dest=option.key, type=_option(option.key, option.kind),
            metavar=option.metavar if not option.choices else "{" + ",".join(option.choices) + "}",
            help=f"{option.help} (default {'picked by Ultralytics' if default is None else default})",
        )


def _option(key: str, kind: str) -> Callable[[str], int | float | str]:
    """An argparse type for one of the training settings, checked as `joda train` will use it."""
    from joda.training_run import check_option

    def parse(text: str) -> int | float | str:
        value: int | float | str = text
        if kind != "choice" and not (kind == "batch" and text == "auto"):
            try:
                value = int(text) if kind == "int" else float(text)
            except ValueError:
                whole = "whole " if kind == "int" else ""
                raise argparse.ArgumentTypeError(f"{text!r} is not a {whole}number") from None
        try:
            return check_option(key, value)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e).removeprefix(f"{key} ")) from None

    return parse


def _add_inspect(sub: argparse._SubParsersAction) -> None:
    from joda.inspection import DEFAULT_THRESHOLD
    from joda.scoring import MAX_THRESHOLD, MIN_THRESHOLD

    parser = sub.add_parser(
        "inspect",
        help="browse a folder's images with a model's Predictions drawn on them",
        description="Show every image in FOLDER (subfolders included) with the Predictions of "
        "MODEL, an ONNX export by Ultralytics (YOLO, RT-DETR) or rfdetr (RF-DETR). When FOLDER has a "
        "joda_metadata.json, or is (part of) a Training set with YOLO label files, the Ground Truth can be "
        "shown alongside. "
        "Nothing in FOLDER is changed. When the window closes, the Marked images are printed on "
        "stdout, one per line (e.g. for annotate --redo), and where it stopped, with the command to "
        "continue from there, on stderr. "
        "Needs ONNX Runtime: ./install.sh --extra inspect",
    )
    parser.add_argument("model", type=Path,
                        help="the model, exported to ONNX (a run's best.onnx, or rfdetr-medium.onnx for RF-DETR)")
    parser.add_argument("folder", type=Path, help="the folder of images to inspect")
    parser.add_argument(
        "--min-confidence", type=float, metavar="C",
        help=f"Confidence threshold to start with, {MIN_THRESHOLD} to {MAX_THRESHOLD}; "
        "change it in the window with the slider or + and - (default: where F1 was best when the "
        f"Training run of MODEL was tested, or {DEFAULT_THRESHOLD} when it does not say)",
    )
    parser.add_argument(
        "--status", nargs="+", choices=list(STATUSES), metavar="STATUS",
        help=f"show only the Pool images with these statuses, one or more of: {', '.join(STATUSES)}; "
        "e.g. --status annotated background; FOLDER must be a Pool (default: every image)",
    )
    parser.add_argument(
        "--test-reserve", action="store_true",
        help="show only the Pool's Test reserve: the images a run of MODEL's Labels is tested on, with their "
        "Ground Truth as it is now; FOLDER must be a Pool (default: every image)",
    )
    parser.add_argument(
        "--start-from", metavar="IMAGE",
        help="open at IMAGE, as printed when an earlier Inspection closed; the images before it "
        "stay reachable (default: the first image)",
    )
    parser.add_argument(
        "--mistakes", action="store_true",
        help="show only the Mistakes: annotated and background images where the Predictions at the "
        "Confidence threshold miss a Ground Truth Box or add one; toggle it in the window with W. "
        "FOLDER needs Ground Truth (default: every image)",
    )
    parser.add_argument(
        "--tiled", action="store_true",
        help="start with tiles on: the model also runs on overlapping tiles of each image the size of its "
        "input, at full resolution, and what it finds there that it did not on the whole image is added, "
        "tagged ▪; toggle it in the window with T. Finds small objects in large photos, but takes a run "
        "per tile, and the threshold was measured without tiles (default: tiles off)",
    )
    parser.add_argument(
        "--tile-overlap", type=float, default=DEFAULT_OVERLAP, metavar="F",
        help=f"how much of a tile's width and height the next tile shares, {MIN_OVERLAP} to {MAX_OVERLAP}; "
        f"an object smaller than the overlap is always whole in some tile (default: {DEFAULT_OVERLAP})",
    )
    parser.set_defaults(inspect_parser=parser)


def _add_add_to_pool(sub: argparse._SubParsersAction) -> None:
    from joda.add_to_pool.checks import DEFAULT_BLUR_THRESHOLD
    from joda.add_to_pool.shares import ShareType
    from joda.add_to_pool.tool import DEFAULT_FRAME_GAP, DEFAULT_MAX_FRAMES_PER_VIDEO, DEFAULT_MIN_SIZE
    from joda.media import MediaTypes

    parser = sub.add_parser(
        "add-to-pool",
        help="pick images and video frames at random from SOURCE into a Pool",
        description="Pick up to N images and video frames at random from SOURCE (subfolders "
        "included) and add them to POOL as numbered JPEGs, recording where each came from in "
        "the Pool's manifest.txt. Adding again continues the numbering and never picks a "
        "source twice.",
    )
    parser.add_argument("source", type=Path, help="the folder of photos and videos to pick from, or one photo or video")
    parser.add_argument("pool", type=Path, help="the Pool to add to, or its Project; made with 'joda init'")
    parser.add_argument("--count", type=int, required=True, metavar="N", help="how many pictures to add at most")
    parser.add_argument(
        "--types", choices=[t.value for t in MediaTypes], default=MediaTypes.BOTH.value,
        help="pick from images, video frames, or both (default: both)",
    )
    parser.add_argument(
        "--share-type", choices=[t.value for t in ShareType], default=ShareType.EQUAL.value,
        help="how picks are divided among folders: equal per folder, square root of a folder's "
        "size, or random over all Source Media (default: equal)",
    )
    parser.add_argument(
        "--seed", type=int, metavar="N",
        help="seed for the random picks, to repeat a run (default: a new one, kept in the manifest)",
    )
    parser.add_argument(
        "--min-size", type=int, default=DEFAULT_MIN_SIZE, metavar="N",
        help=f"skip images and videos whose shorter side is under N px (default: {DEFAULT_MIN_SIZE})",
    )
    parser.add_argument(
        "--filter-blur", type=float, nargs="?", const=DEFAULT_BLUR_THRESHOLD, metavar="N",
        help=f"skip pictures blurrier than N (default when given without N: "
        f"{DEFAULT_BLUR_THRESHOLD:g}; higher is stricter)",
    )
    parser.add_argument(
        "--frame-gap", type=float, default=DEFAULT_FRAME_GAP, metavar="SECONDS",
        help="frames of one video lie at least this far apart, so a video shorter than about 1.25 times "
        f"this gives one frame and a longer one more (default: {DEFAULT_FRAME_GAP:g})",
    )
    parser.add_argument(
        "--max-frames-per-video", type=int, default=DEFAULT_MAX_FRAMES_PER_VIDEO, metavar="N",
        help="frames one video gives at most, counting earlier runs, so a long video cannot fill the Pool "
        f"with near-duplicates (default: {DEFAULT_MAX_FRAMES_PER_VIDEO})",
    )
    parser.add_argument(
        "--ignore", action="append", default=[], metavar="PATTERN",
        help="a filename or glob pattern never to pick, e.g. car.png or 'IMG_*'; "
        "case-insensitive; repeat for more",
    )
    parser.add_argument(
        "--ignore-folder", action="append", default=[], metavar="PATTERN",
        help="skip every folder whose name matches this glob pattern, at any depth, with "
        "everything inside it, e.g. 'screens*'; case-insensitive; repeat for more",
    )
    parser.add_argument(
        "--recorded-source", metavar="TEXT",
        help="for a single-file SOURCE that will not stay where it is: record TEXT as its source in the "
        "Manifest instead of its path, e.g. upload:IMG_2041.jpg (the Dashboard's uploads)",
    )
    parser.add_argument("--verbose", action="store_true", help="show per-file detail")
    parser.set_defaults(add_parser=parser)


def _default_ui(session: AnnotationSession) -> None:
    from joda.annotate_ui import run_annotation_window  # Tkinter is only needed here

    run_annotation_window(session)


def _default_remote_ui(session: AnnotationSession, host: str | None, port: int | None, project: str) -> None:
    from joda.annotate_web.serve import run_remote_session  # FastAPI is only needed here

    run_remote_session(session, host=host, port=port, project=project)


def _default_sort_ui(session: SortSession) -> None:
    from joda.sorting_ui import run_sort_window  # Tkinter is only needed here

    run_sort_window(session)


def _default_sort_remote_ui(session: SortSession, host: str | None, port: int | None, project: str) -> None:
    from joda.sorting_web.serve import run_sort_session  # FastAPI is only needed here

    run_sort_session(session, host=host, port=port, project=project)


def _default_inspect_ui(session: InspectionSession, labels: list[str]) -> None:
    from joda.inspect_ui import run_inspection_window  # Tkinter is only needed here

    run_inspection_window(session, labels)


def _default_load_model(model: Path, min_score: float) -> Detector:
    from joda.detector import load_detector

    return load_detector(model, min_score)


def main(
    argv: list[str] | None = None,
    ui: Callable[[AnnotationSession], None] = _default_ui,
    inspect_ui: Callable[[InspectionSession, list[str]], None] = _default_inspect_ui,
    load_model: Callable[[Path, float], Detector] = _default_load_model,
    trainer: Trainer | None = None,
    ask: Callable[[str], bool | None] | None = None,
    remote_ui: Callable[[AnnotationSession, str | None, int | None, str], None] = _default_remote_ui,
    sort_ui: Callable[[SortSession], None] = _default_sort_ui,
    sort_remote_ui: Callable[[SortSession, str | None, int | None, str], None] = _default_sort_remote_ui,
) -> int:
    args = _build_parser().parse_args(argv)
    command_line = shlex.join(["joda", *(sys.argv[1:] if argv is None else argv)])
    try:
        if args.command == "init":
            return _init(args, command_line)
        if args.command == "add-to-pool":
            return _add_to_pool(args, command_line)
        if args.command == "inspect":
            return _inspect(args, inspect_ui, load_model, command_line)
        if args.command == "train":
            return _train(args, command_line, trainer, ask)
        if args.command == "serve":
            return _serve(args)
        if args.command == "test":
            return _test(args, command_line, trainer)
        if args.command == "quantize":
            return _quantize(args, command_line)
        if args.command == "reshuffle":
            return _reshuffle(args, command_line, ask)
        if args.command == "attribute":
            return _attribute(args, command_line, ask)
        if args.command == "sort-boxes":
            return _sort_boxes(args, sort_ui, sort_remote_ui, command_line)
        if args.remote:
            ui = _remote(args, remote_ui)
        elif args.host is not None or args.port is not None:
            raise JodaError("--host and --port are for annotate --remote")
        return _annotate(args, ui, load_model, command_line)
    except JodaError as e:
        print(f"joda: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("joda: stopped", file=sys.stderr)
        return 130


def _require_pool(folder: Path) -> None:
    """Refuse a folder that is not a Pool: Pools are started with joda init (ADR 0010)."""
    if not (folder / METADATA_FILENAME).is_file():
        raise JodaError(
            f"{folder} is not a Pool (it has no {METADATA_FILENAME}); start one with "
            f"'joda init PROJECT --labels ...', or run 'joda init' on the folder around a pool/ to adopt it"
        )


def _init(args: argparse.Namespace, command_line: str) -> int:
    from joda.project import init_project

    example_only = [flag for flag, value in (("--images", args.images), ("--annotated", args.annotated),
                                             ("--seed", args.seed)) if value is not None]
    if args.example is not None:
        if conflicting := [flag for flag, given in (("--from", args.source is not None),
                                                     ("--labels", args.labels is not None),
                                                     ("--format", args.format != "auto"),
                                                     ("--hardlink", args.hardlink),
                                                     ("--draw-reserve", args.draw_reserve)) if given]:
            raise JodaError(f"--example brings its own pictures and Labels; leave out {', '.join(conflicting)}")
        return _init_example(args, command_line)
    if example_only:
        raise JodaError(f"{', '.join(example_only)} {'goes' if len(example_only) == 1 else 'go'} with --example")
    if args.source is not None:
        return _init_from(args, command_line)
    if args.hardlink or args.draw_reserve or args.format != "auto":
        raise JodaError("--format, --hardlink and --draw-reserve go with --from")
    report = init_project(args.project, args.labels, args.reserve, args.reserve_backgrounds,
                          command=command_line)
    pool = report.pool
    print(f"{'Adopted the Pool in' if report.adopted else 'Started a Project in'} {report.folder}")
    print(f"  Labels: {', '.join(pool.labels)}")
    print(f"  Test reserve: {pool.reserve_fraction:.0%} of the images with Boxes, "
          f"{describe_background_ratio(pool.reserve_background_ratio)}")
    print(f"Next: joda add-to-pool SOURCE {report.folder} --count N, then joda annotate {report.folder}")
    return 0


def _init_from(args: argparse.Namespace, command_line: str) -> int:
    from joda.project import init_from_dataset

    report = init_from_dataset(args.project, args.source, args.format, args.labels, args.reserve,
                               args.reserve_backgrounds, args.hardlink, args.draw_reserve, command=command_line)
    for warning in report.warnings:
        print(f"joda: warning: {warning}", file=sys.stderr)
    pool = report.pool
    how = f", {report.linked} of them hard links" if report.linked else ", copied"
    print(f"Started a Project in {report.folder} from a {report.format.upper()} dataset: "
          f"{report.images} images{how}")
    background = f"{report.background} Background {'image' if report.background == 1 else 'images'}"
    print(f"  {report.annotated} with Boxes, {background}, {report.unannotated} Unannotated")
    print(f"  Labels: {', '.join(pool.labels)}")
    source = "the dataset's test Split" if report.reserve_from_test_split else "drawn"
    reserved = len(pool.reserved())
    print(f"  Test reserve: {reserved} {'image' if reserved == 1 else 'images'}, {source}; later images "
          f"{pool.reserve_fraction:.0%} of those with Boxes, "
          f"{describe_background_ratio(pool.reserve_background_ratio)}")
    print(f"Next: joda annotate {report.folder}" if report.unannotated else f"Next: joda train yolo {report.folder}")
    return 0


def _init_example(args: argparse.Namespace, command_line: str) -> int:
    from joda.project import init_example

    images = DEFAULT_EXAMPLE_IMAGES if args.images is None else args.images
    print(f"Drawing {images} {'picture' if images == 1 else 'pictures'} of {args.example}...")
    report = init_example(args.project, args.example, images, args.annotated, args.seed, args.reserve,
                          args.reserve_backgrounds, command=command_line)
    pool = report.pool
    print(f"Started a Project in {report.folder} from the example {report.example}: {report.images} images")
    background = f"{report.background} Background {'image' if report.background == 1 else 'images'}"
    print(f"  {report.annotated} with Boxes, {background}, {report.unannotated} Unannotated")
    print(f"  Labels: {', '.join(pool.labels)}")
    reserved = len(pool.reserved())
    print(f"  Test reserve: {reserved} {'image' if reserved == 1 else 'images'}, drawn; later images "
          f"{pool.reserve_fraction:.0%} of those with Boxes, "
          f"{describe_background_ratio(pool.reserve_background_ratio)}")
    print(f"Next: joda annotate {report.folder}" if report.unannotated else f"Next: joda train yolo {report.folder}")
    return 0


def _remote(args: argparse.Namespace, remote_ui, command: str = "annotate") -> Callable[[Any], None]:
    """The UI of `command` --remote; refuses a missing FastAPI or a bad address before the Pool is opened."""
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError:
        raise JodaError(f"{command} --remote needs the Dashboard's extras: pip install 'joda[dashboard]'") from None
    from joda.device.serve import choose_host

    host = choose_host(args.host)
    if args.port is not None and not 0 <= args.port <= 65535:
        raise JodaError(f"--port {args.port} is not a port (0-65535)")
    project = args.folder.expanduser().resolve()
    name = project.parent.name if project.name == "pool" else project.name
    return lambda session: remote_ui(session, host, args.port, name)


def _annotate(args: argparse.Namespace, ui: Callable[[AnnotationSession], None],
              load_model: Callable[[Path, float], Detector], command_line: str) -> int:
    from joda.lock import hold_pool
    from joda.project import resolve_pool

    folder = resolve_pool(args.folder)
    if not folder.is_dir():
        raise JodaError(f"{folder} is not a folder")
    _require_pool(folder)
    with hold_pool(folder, command_line):  # one command changes a Pool at a time (ADR 0014)
        started = log_now()
        options = AnnotateOptions(labels=args.labels, redo=args.redo, only=args.only_labels,
                                  suggest_from=args.suggest_from)
        opened = open_annotation(folder, options, load_model, lambda message: print(message, file=sys.stderr))
        if opened.missing:
            print(
                f"joda: warning: {len(opened.missing)} recorded image(s) are no longer in the folder "
                f"(their entries are kept): {', '.join(opened.missing)}",
                file=sys.stderr,
            )
        if opened.decided:
            print(f"Decided {opened.decided} annotated images for the Test reserve, "
                  f"{opened.reserved} of them reserved for Test")
        session = opened.session
        if session is None:
            print(opened.nothing)
            log_annotate(folder, started, command_line, Summary(), opened.added, opened.only, None)
            return 0
        try:
            ui(session)
        finally:
            log_annotate(folder, started, command_line, session.summary, opened.added, opened.only,
                         session.suggesting_from)
        return 0


def _attribute(args: argparse.Namespace, command_line: str, ask: Callable[[str], bool | None] | None) -> int:
    from joda.attribute_changes import ASKS, AttributeChange, log_attribute
    from joda.lock import hold_pool
    from joda.project import resolve_pool
    from joda.train import ask_in_terminal

    change = AttributeChange(args.action, args.label, args.name, list(args.choices), args.choice, args.to)
    change.check_complete()
    folder = resolve_pool(args.folder)
    _require_pool(folder)
    with hold_pool(folder, command_line):  # one command changes a Pool at a time (ADR 0014)
        started = log_now()
        pool = Pool.open(folder)
        if change.action in ASKS and not args.yes:
            boxes = change.affected(pool)
            answer = (ask or (lambda question: ask_in_terminal(question, default=False)))(change.question(boxes))
            if answer is None:
                raise JodaError(f"no terminal to ask; pass -y to {change.action.replace('-', ' ')}")
            if not answer:
                print("Nothing changed")
                return 0
        boxes = change.apply(pool)
        log_attribute(folder, started, command_line, change, boxes)
    attribute = change.to if change.action == "rename" and change.to else change.attribute
    if change.action == "delete":
        print(f"Deleted {change.label}'s {change.attribute}; {boxes} Boxes lost their value")
        return 0
    defined = pool.attribute(change.label, attribute)
    changed = f" ({boxes} Boxes changed)" if boxes else ""
    print(f"{change.label}'s {attribute}: {', '.join(defined.choices)}{changed}")
    if unset := len(pool.unset(change.label, attribute)):
        print(f"{unset} {change.label} Boxes without {attribute}; set it with "
              f"'joda sort-boxes {args.folder} --label {change.label} --attribute {attribute}'")
    return 0


def _sort_boxes(args: argparse.Namespace, ui: Callable[[SortSession], None],
                remote_ui: Callable[[SortSession, str | None, int | None, str], None], command_line: str) -> int:
    from joda.lock import hold_pool
    from joda.project import resolve_pool

    if args.remote:
        ui = _remote(args, remote_ui, "sort-boxes")
    elif args.host is not None or args.port is not None:
        raise JodaError("--host and --port are for sort-boxes --remote")
    folder = resolve_pool(args.folder)
    if not folder.is_dir():
        raise JodaError(f"{folder} is not a folder")
    _require_pool(folder)
    with hold_pool(folder, command_line):  # one command changes a Pool at a time (ADR 0014)
        started = log_now()
        session = SortSession(Pool.open(folder), args.label, args.attribute)
        try:
            ui(session)
        finally:
            log_sort(folder, started, command_line, session)
        summary = session.summary

        def boxes(count: int) -> str:
            return f"{count} {'Box' if count == 1 else 'Boxes'}"

        print(f"Sorted {boxes(summary.sorted_total)}, deleted {summary.deleted}, skipped {summary.skipped}")
        if left := session.boxes_left:
            print(f"{boxes(left)} of {args.label} without {args.attribute} left; continue with "
                  f"'joda sort-boxes {args.folder} --label {args.label} --attribute {args.attribute}'")
        else:
            print(f"Every {args.label} Box has its {args.attribute} now")
        return 0


def _inspect(
    args: argparse.Namespace,
    ui: Callable[[InspectionSession, list[str]], None],
    load_model: Callable[[Path, float], Detector],
    command_line: str,
) -> int:
    options = InspectOptions(
        model=args.model, folder=args.folder, min_confidence=args.min_confidence, status=args.status or [],
        test_reserve=args.test_reserve, start_from=args.start_from, mistakes=args.mistakes, tiled=args.tiled,
        tile_overlap=args.tile_overlap,
    )
    try:
        opened = open_inspection(options, load_model, lambda message: print(message, file=sys.stderr))
    except InvalidOption as e:
        args.inspect_parser.error(str(e))
    session = opened.session
    ui(session, opened.labels)

    marked = session.marked
    if marked:
        print(f"{len(marked)} marked image{'s' if len(marked) != 1 else ''}:", file=sys.stderr)
        for name in marked:
            print(name)
    else:
        print("No images marked.", file=sys.stderr)
    index, total = session.position
    print(
        f"Stopped at {session.image_name} ({index} of {total}); to continue: "
        f"{_continue_command(command_line, session.image_name, session.only_mistakes, session.tiled)}",
        file=sys.stderr,
    )
    return 0


def _continue_command(command_line: str, image: str, mistakes: bool, tiled: bool = False) -> str:
    """The inspect command as typed, with --start-from set to `image` and --mistakes and --tiled as it ended."""
    words = shlex.split(command_line)
    kept: list[str] = []
    skip = False
    for word in words:
        if skip:
            skip = False
        elif word == "--start-from":
            skip = True
        elif not word.startswith("--start-from=") and word not in ("--mistakes", "--tiled"):
            kept.append(word)
    options = [*(["--mistakes"] if mistakes else []), *(["--tiled"] if tiled else []), "--start-from", image]
    if "--" in kept:  # as the Dashboard starts it: options go before the positionals
        at = kept.index("--")
        return shlex.join([*kept[:at], *options, *kept[at:]])
    return shlex.join([*kept, *options])


def _train(
    args: argparse.Namespace,
    command_line: str,
    trainer: Trainer | None,
    ask: Callable[[str], bool | None] | None,
) -> int:
    from joda.project import resolve_pool
    from joda.train import ask_in_terminal, run_training
    from joda.trainers import trainer_for
    from joda.training_run import FAMILIES, family_options

    family = FAMILIES[args.family]
    args.folder = resolve_pool(args.folder)
    outcome = run_training(
        family,
        args.folder,
        args.runs,
        model=args.model,
        name=args.name,
        yes=args.yes,
        ask=ask or ask_in_terminal,
        trainer=trainer or trainer_for(family),
        command_line=command_line,
        plan=_plan_for_training(args),
        note=args.note,
        log=not sys.stdout.isatty(),  # e.g. started by the Dashboard (ADR 0013)
        options={option.key: getattr(args, option.key) for option in family_options(family)},
    )
    return 130 if outcome.interrupted else 0


def _test(args: argparse.Namespace, command_line: str, trainer: Trainer | None) -> int:
    from joda.reserve_test import test_runs
    from joda.trainers import trainer_for

    trainers = (lambda family: trainer) if trainer else trainer_for
    tested = test_runs(args.project.expanduser().resolve(), args.runs, args.all, trainers, command_line)
    done = [t.run for t in tested if t.evaluation]
    skipped: dict[str, list[str]] = {}  # runs by why they were skipped
    for t in tested:
        if t.skipped:
            skipped.setdefault(t.skipped, []).append(t.run)
    print(f"\nTested {len(done)} {'run' if len(done) == 1 else 'runs'}"
          + "".join(f"; {len(runs)} {why} ({', '.join(runs)})" for why, runs in skipped.items()), file=sys.stderr)
    return 0


def _quantize(args: argparse.Namespace, command_line: str) -> int:
    from joda.quantize import quantize_run
    from joda.evaluation import format_evaluation

    made = quantize_run(args.project.expanduser().resolve(), args.run, args.precision, command_line)
    model = made.folder / "model.onnx"
    before, after = made.baseline.overall, made.evaluation.overall
    print("\n" + format_evaluation(made.evaluation, model).replace(
        "model.onnx on", f"{args.run}'s {args.precision.upper()} model on", 1), file=sys.stderr)
    print(f"\nAgainst the export, scored the same way: mAP50-95 {before.map50_95:.3f} -> {after.map50_95:.3f} "
          f"({after.map50_95 - before.map50_95:+.3f}), mAP50 {before.map50:.3f} -> {after.map50:.3f} "
          f"({after.map50 - before.map50:+.3f}); {made.baseline_size / 1e6:.1f} MB -> {made.size / 1e6:.1f} MB",
          file=sys.stderr)
    print(f"Quantized model: {model}", file=sys.stderr)
    return 0


def _reshuffle(args: argparse.Namespace, command_line: str, ask: Callable[[str], bool | None] | None) -> int:
    from joda.reshuffle import reshuffle_project
    from joda.train import ask_in_terminal

    reshuffle_project(args.project.expanduser().resolve(), args.reserve, args.reserve_backgrounds, args.yes,
                      ask or (lambda question: ask_in_terminal(question, default=False)), command_line)
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        from joda.dashboard.serve import serve
    except ImportError as e:
        raise JodaError(
            f"joda serve needs FastAPI and uvicorn ({e.name} is missing); install them with "
            "'./install.sh --extra dashboard' (or 'uv sync --extra dashboard', or pip install 'joda[dashboard]')"
        ) from e
    serve(args.project, args.port, open_browser=not args.no_browser, dev_page=args.dev_page,
          api_docs=args.api_docs)
    return 0


def _plan_for_training(args: argparse.Namespace) -> Plan | None:
    """The division of FOLDER into Splits when it is a Pool; None for a Training set."""
    folder = args.folder
    is_pool, is_set = (folder / METADATA_FILENAME).is_file(), (folder / DATA_YAML).is_file()
    if is_pool and is_set:
        raise JodaError(f"{folder} holds both {METADATA_FILENAME} and {DATA_YAML}; "
                        "is it a Pool or a Training set? Keep one of them")
    if folder.is_dir() and not is_pool and not is_set:
        raise JodaError(f"{folder} is neither a Pool (it has no {METADATA_FILENAME}; run 'joda annotate' "
                        f"on it first) nor a Training set (it has no {DATA_YAML})")
    pool_options = [f"--{name.replace('_', '-')}" for name in ("val", "backgrounds", "count", "seed", "only_labels",
                                                                     "classes", "classes_file", "class_map",
                                                                     "without_folders")
                    if getattr(args, name) is not None]
    if not is_pool:
        if pool_options:
            raise JodaError(f"{', '.join(pool_options)} only apply when FOLDER is a Pool; "
                            f"{folder} has no {METADATA_FILENAME}")
        return None
    pool = Pool.open(folder)
    classes = None
    if args.classes_file is not None:
        classes = read_class_map(args.classes_file, pool)
    elif args.class_map is not None:
        classes = parse_class_map(args.class_map, pool, "the --class-map")
    plan = plan_training_set(
        pool,
        val=DEFAULT_VAL if args.val is None else args.val,
        backgrounds=args.backgrounds,
        seed=args.seed,
        count=args.count,
        only_labels=args.only_labels,
        without_folders=args.without_folders,
        by=parse_by(args.classes) if args.classes else None,
        classes=classes,
    )
    for warning in plan.warnings:
        print(f"joda: warning: {warning}", file=sys.stderr)
    print(_summary_table(plan), file=sys.stderr)
    for gap in plan.label_gaps():
        print(f"joda: warning: {gap}", file=sys.stderr)
    return plan


def _summary_table(plan: Plan) -> str:
    labels = plan.labels
    rows = [["Split", "Images", "Backgrounds", "", *labels]]
    for split in SPLITS:
        names = plan.splits[split]
        if not names:
            continue
        backgrounds = sum(1 for n in names if not plan.boxes(n))
        per_label = {label: 0 for label in labels}
        for name in names:
            for box in plan.boxes(name):
                per_label[box.label] += 1
        rows.append([
            split, str(len(names)), str(backgrounds), f"({backgrounds / len(names):.0%})",
            *(str(per_label[label]) for label in labels),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w)
                  for i, (cell, w) in enumerate(zip(row, widths, strict=True)))
        for row in rows
    )


class _CliFormatter(logging.Formatter):
    """'joda: warning: ...' for problems, the bare message for progress."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.levelno >= logging.WARNING:
            return f"joda: {record.levelname.lower()}: {message}"
        return message


def _show_tool_messages(verbose: bool) -> None:
    log = logging.getLogger("joda")
    if not any(isinstance(h.formatter, _CliFormatter) for h in log.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_CliFormatter())
        log.addHandler(handler)
    log.setLevel(logging.DEBUG if verbose else logging.INFO)


def _add_to_pool(args: argparse.Namespace, command_line: str) -> int:
    from joda.add_to_pool.shares import ShareType
    from joda.add_to_pool.tool import add_to_pool
    from joda.media import MediaTypes

    parser = args.add_parser
    if not (args.source.is_dir() or args.source.is_file()):
        parser.error(f"not a folder or a file: {args.source}")
    if args.recorded_source is not None and not args.source.is_file():
        parser.error("--recorded-source is only for a single-file SOURCE")
    if args.count < 1:
        parser.error("--count must be at least 1")
    if args.min_size < 1:
        parser.error("--min-size must be at least 1")
    if args.filter_blur is not None and args.filter_blur < 0:
        parser.error("--filter-blur must be 0 or more")
    if not args.frame_gap > 0:
        parser.error("--frame-gap must be more than 0 seconds")
    if args.max_frames_per_video < 1:
        parser.error("--max-frames-per-video must be at least 1")

    from joda.project import resolve_pool

    _show_tool_messages(args.verbose)
    add_to_pool(
        args.source,
        resolve_pool(args.pool),
        count=args.count,
        types=MediaTypes(args.types),
        share_type=ShareType(args.share_type),
        seed=args.seed,
        min_size=args.min_size,
        filter_blur=args.filter_blur,
        frame_gap=args.frame_gap,
        max_frames_per_video=args.max_frames_per_video,
        ignore=frozenset(args.ignore),
        ignore_folders=frozenset(args.ignore_folder),
        command=command_line,
        recorded_source=args.recorded_source,
    )
    return 0
