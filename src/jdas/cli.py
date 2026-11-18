"""The `jdas` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from jdas.dataset import METADATA_FILENAME, Dataset, JdasError
from jdas.merge import merge_datasets
from jdas.session import AnnotationSession
from jdas.structure import SPLITS, Plan, plan_training_set, write_yolo

DEFAULT_OUTPUT_NAME = "training_set"


def _parse_labels(value: str) -> list[str]:
    return [label.strip() for label in value.split(",")]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jdas", description="Data annotation and structuring for image datasets."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    annotate = sub.add_parser(
        "annotate",
        help="draw labelled boxes on a folder's images",
        description=(
            "Show each Unannotated image in FOLDER and record its Boxes in "
            "jdas_metadata.json. Images with an EXIF rotation tag are rewritten "
            "upright when saved or lost."
        ),
    )
    annotate.add_argument("folder", type=Path)
    annotate.add_argument(
        "--labels",
        type=_parse_labels,
        help="comma-separated Label set, e.g. 'cat,dog'; required on the first run, "
        "new labels are appended to the stored set",
    )
    annotate.add_argument(
        "--redo",
        nargs="+",
        metavar="IMAGE",
        help="re-open only these images (annotated, lost or not) for editing",
    )

    structure = sub.add_parser(
        "structure",
        help="turn an annotated folder into a Training set split into train/val/test",
        description=(
            "Copy FOLDER's annotated images into a Training set divided into Splits. "
            "Frames from one video (per dataset-picker's manifest.txt) stay in one Split."
        ),
    )
    structure.add_argument("folder", type=Path, help="the annotated Dataset folder")
    structure.add_argument(
        "output",
        type=Path,
        nargs="?",
        help=f"where to write the Training set; must not exist or be empty "
        f"(default: '{DEFAULT_OUTPUT_NAME}' next to FOLDER)",
    )
    structure.add_argument("--val", type=float, default=0.2, help="fraction of images for val (default 0.2)")
    structure.add_argument("--test", type=float, default=0.0, help="fraction of images for test (default 0)")
    structure.add_argument(
        "--negatives",
        type=float,
        help="Negative ratio in every Split, 0 to below 1 (default 0.1; "
        "an explicit ratio that cannot be reached is an error)",
    )
    structure.add_argument("--seed", type=int, help="seed for a repeatable split (default: random, recorded)")
    structure.add_argument("--format", choices=["yolo"], default="yolo", help="output format (default yolo)")

    merge = sub.add_parser(
        "merge",
        help="combine annotated Dataset folders into a new one",
        description=(
            "Copy every image except Lost ones from two or more Dataset folders into OUTPUT, "
            "renumbered 0001, 0002, ... in the order given, with a merged jdas_metadata.json "
            "and manifest.txt. All folders must have the same Label set."
        ),
    )
    merge.add_argument("folders", type=Path, nargs="+", metavar="FOLDER", help="Dataset folders, then OUTPUT")
    merge.set_defaults(merge_parser=merge)
    return parser


def _default_ui(session: AnnotationSession) -> None:
    from jdas.ui import run_annotation_window  # Tkinter is only needed here

    run_annotation_window(session)


def main(
    argv: list[str] | None = None,
    ui: Callable[[AnnotationSession], None] = _default_ui,
) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "merge" and len(args.folders) < 3:
        args.merge_parser.error("needs at least two Dataset folders and an output folder")
    try:
        if args.command == "merge":
            return _merge(args.folders[:-1], args.folders[-1])
        if args.command == "structure":
            return _structure(args)
        return _annotate(args, ui)
    except JdasError as e:
        print(f"jdas: error: {e}", file=sys.stderr)
        return 1


def _annotate(args: argparse.Namespace, ui: Callable[[AnnotationSession], None]) -> int:
    if not args.folder.is_dir():
        raise JdasError(f"{args.folder} is not a folder")
    dataset = Dataset.open(args.folder, labels=args.labels)

    missing = dataset.missing_images()
    if missing:
        print(
            f"jdas: warning: {len(missing)} recorded image(s) are no longer in the folder "
            f"(their entries are kept): {', '.join(missing)}",
            file=sys.stderr,
        )

    queue = dataset.queue(redo=args.redo)
    if not queue:
        print("Nothing to annotate: every image is annotated or lost.")
        return 0

    ui(AnnotationSession(dataset, queue))
    return 0


def _structure(args: argparse.Namespace) -> int:
    if not args.folder.is_dir():
        raise JdasError(f"{args.folder} is not a folder")
    if not (args.folder / METADATA_FILENAME).exists():
        raise JdasError(f"{args.folder} has no {METADATA_FILENAME}; run 'jdas annotate' on it first")
    output = args.output or args.folder.resolve().parent / DEFAULT_OUTPUT_NAME

    plan = plan_training_set(
        Dataset.open(args.folder), val=args.val, test=args.test, negatives=args.negatives, seed=args.seed
    )
    for warning in plan.warnings:
        print(f"jdas: warning: {warning}", file=sys.stderr)
    write_yolo(plan, output)

    print(_summary_table(plan))
    for gap in plan.label_gaps():
        print(f"jdas: warning: {gap}", file=sys.stderr)
    print(f"Training set written to {output} (seed {plan.seed})")
    return 0


def _summary_table(plan: Plan) -> str:
    labels = plan.dataset.labels
    rows = [["Split", "Images", "Negatives", "", *labels]]
    for split in SPLITS:
        names = plan.splits[split]
        if not names:
            continue
        negatives = sum(1 for n in names if not plan.boxes(n))
        per_label = {label: 0 for label in labels}
        for name in names:
            for box in plan.boxes(name):
                per_label[box.label] += 1
        rows.append([
            split, str(len(names)), str(negatives), f"({negatives / len(names):.0%})",
            *(str(per_label[label]) for label in labels),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths)))
        for row in rows
    )


def _merge(inputs: list[Path], output: Path) -> int:
    report = merge_datasets(inputs, output)
    for warning in report.warnings:
        print(f"jdas: warning: {warning}", file=sys.stderr)
    for entry in report.inputs:
        parts = [f"{entry.copied} copied"]
        if entry.lost:
            parts.append(f"{entry.lost} Lost left out")
        if entry.duplicates:
            parts.append(f"{entry.duplicates} duplicate{'s' if entry.duplicates != 1 else ''} skipped")
        print(f"{entry.folder}: {', '.join(parts)}")
    print(f"Merged {report.total} images into {output}")
    return 0
