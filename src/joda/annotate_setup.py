"""Opening an annotate session: from annotate's options to an AnnotationSession, for any UI.

`joda annotate` opens it in the Tkinter window, or with --remote on a device (ADR 0036); the
Dashboard holds it itself and shows it over its page (ADR 0047), as it does an Inspection with
joda.inspect_setup. All of them refuse the same things, in the same order, and say the same
things. The caller holds the Pool's lock (ADR 0014) from before this until the session ends.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from joda.annotation import AnnotationSession
from joda.errors import JodaError
from joda.pool import Pool

if TYPE_CHECKING:
    from joda.suggestions import LoadModel


@dataclass(frozen=True)
class AnnotateOptions:
    labels: list[str] | None = None  # the whole Label set to have: the Pool's, with Labels to add at the end
    redo: list[str] | None = None  # only re-open these images
    only: list[str] | None = None  # check the images for these Labels only (ADR 0034)
    suggest_from: Path | None = None  # a Training run's ONNX model, for Suggestions (ADR 0045)


@dataclass
class OpenedAnnotation:
    """A session to show, or why there is none, and what opening it did to the Pool."""

    session: AnnotationSession | None  # None: nothing to annotate
    nothing: str = ""  # why there is nothing to annotate
    added: list[str] = field(default_factory=list)  # Labels added to the Label set
    only: list[str] | None = None  # the Labels checked, in Label set order; None: every Label
    missing: list[str] = field(default_factory=list)  # recorded images no longer in the folder
    decided: int = 0  # annotated images decided for the Test reserve now
    reserved: int = 0  # of those, the ones reserved for Test


def annotate_args(folder: Path, options: AnnotateOptions, remote: bool = False) -> list[str]:
    """`joda annotate`'s arguments for these options: what the Dashboard starts with --remote, and
    the command a session held by `joda serve` logs as its own, to be run again from a terminal (ADR 0047)."""
    args: list[str] = []
    if options.labels:
        args.append(f"--labels={','.join(options.labels)}")
    if options.redo:
        args += ["--redo", *options.redo]
    if options.only:
        args.append(f"--only-labels={','.join(options.only)}")
    if options.suggest_from is not None:
        args.append(f"--suggest-from={options.suggest_from}")
    return [*args, *(["--remote"] if remote else []), "--", str(folder)]


def open_annotation(folder: Path, options: AnnotateOptions, load_model: LoadModel,
                    say: Callable[[str], None] = lambda message: None) -> OpenedAnnotation:
    """Change the Label set if asked, decide the Test reserve, and open a session on the queue.

    Refused before the Pool changes: Labels to check that the Label set lacks, and a model that
    cannot suggest. `say` tells of a slow step (loading the model).
    """
    labels_before = Pool.open(folder).labels if options.labels else None
    # Checked before the Label set changes: a refused command changes nothing.
    label_set = options.labels or Pool.open(folder).labels
    if options.only and (unknown := [label for label in options.only if label not in label_set]):
        raise JodaError(f"--only-labels names {', '.join(unknown)}, which the Label set "
                        f"({', '.join(label_set)}) does not have")
    suggester = None
    if options.suggest_from is not None:  # a model that cannot suggest is refused before the Pool changes
        from joda.suggestions import open_suggester

        checking = [label for label in label_set if options.only is None or label in options.only]
        suggester = open_suggester(options.suggest_from, checking, load_model, say)

    pool = Pool.open(folder, labels=options.labels)
    opened = OpenedAnnotation(session=None, missing=pool.missing_images())
    opened.added = [label for label in pool.labels if labels_before is not None and label not in labels_before]
    opened.decided, opened.reserved = pool.decide_undecided()
    if options.only is not None:
        opened.only = [label for label in pool.labels if label in options.only]  # in Label set order
    queue = pool.queue(redo=options.redo, only=opened.only)
    if not queue:
        what = "annotated for every Label" if opened.only is None else f"checked for {', '.join(opened.only)}"
        opened.nothing = f"Nothing to annotate: every image is {what}, or Discarded."
        return opened
    opened.session = AnnotationSession(pool, queue, only=opened.only, suggest=suggester,
                                       suggesting_from=suggester.run if suggester else None)
    return opened
