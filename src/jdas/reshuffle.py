"""`jdas reshuffle`: draw a new Test reserve from the images not reserved now (ADR 0035).

The old reserve goes to train and val, and a new Reserve draw begins. Runs trained
under an earlier draw learned from some of the new reserve's images, so `jdas test`
no longer scores them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from jdas.errors import JdasError
from jdas.lock import hold_pool
from jdas.pool import BackgroundRatio, Pool, ReshufflePlan, describe_background_ratio
from jdas.project_layout import POOL_DIR, PROJECT_FILENAME, RUNS_DIR
from jdas.project_log import append_event, now
from jdas.training_run import best_weights, read_record, reserve_draw_of, running_in

QUESTION = "Reshuffle the Test reserve? This cannot be undone. [y/N] "


def reshuffle_project(
    project: Path,
    fraction: float | None,
    background_ratio: BackgroundRatio | None,
    yes: bool,
    ask: Callable[[str], bool | None],
    command_line: str,
    say: Callable[[str], None] = print,
    warn: Callable[[str], None] = lambda message: print(f"jdas: warning: {message}", file=sys.stderr),
) -> ReshufflePlan | None:
    """Show what a Reshuffle of `project`'s Pool would draw, ask, and draw it; None when the answer is no.

    `fraction` and `background_ratio` are the new settings, the current ones when None; `background_ratio`
    may be PROPORTIONAL (ADR 0037).
    """
    if not (project / PROJECT_FILENAME).is_file():
        raise JdasError(f"{project} is not a Project (it has no {PROJECT_FILENAME})")
    pool_dir, runs = project / POOL_DIR, project / RUNS_DIR
    with hold_pool(pool_dir, command_line):  # one command changes a Pool at a time (ADR 0014)
        if busy := running_in(runs):
            raise JdasError(f"{busy.describe()} is training or testing, with a Training set built from the Test "
                            "reserve a Reshuffle replaces; reshuffle when it has finished")
        pool = Pool.open(pool_dir)
        plan = pool.plan_reshuffle(fraction, background_ratio)
        for warning in plan.warnings:
            warn(warning)
        _show(project, pool, plan, scored_runs(runs, pool.reserve_draw), say)
        if not yes:
            answer = ask(QUESTION)
            if answer is None:
                raise JdasError("no terminal to ask; pass -y to reshuffle")
            if not answer:
                say("Nothing changed.")
                return None
        drawn = now()
        pool.reshuffle(plan, drawn)
        append_event(pool_dir, {
            "event": "reshuffle", "started": drawn, "ended": now(), "command": command_line, "draw": plan.draw,
            "fraction": plan.fraction, "background_ratio": plan.background_ratio,
            "into": plan.moved_in, "out_of": plan.moved_out,
        })
    say(f"Reshuffled: the Test reserve is Reserve draw {plan.draw}. Train on it to score models on it.")
    return plan


def scored_runs(runs: Path, draw: int) -> list[str]:
    """The runs with weights that `jdas test` scores now, under `draw`, and will not after a Reshuffle."""
    if not runs.is_dir():
        return []
    names = []
    for run_dir in sorted(p for p in runs.iterdir() if p.is_dir() and not p.name.startswith(".")):
        record = read_record(run_dir)
        if record is None or reserve_draw_of(record) != draw:
            continue
        if best_weights(run_dir, record.get("family")).is_file():
            names.append(run_dir.name)
    return names


def _show(project: Path, pool: Pool, plan: ReshufflePlan, scored: list[str], say: Callable[[str], None]) -> None:
    with_boxes = sum(1 for name in plan.reserved if pool.annotation(name))
    backgrounds = plan.moved_in - with_boxes
    say(f"Reshuffle the Test reserve of {project} into Reserve draw {plan.draw}:")
    say(f"  Into the Test reserve: {_images(plan.moved_in)} ({with_boxes} with Boxes, {backgrounds} Background "
        f"{'image' if backgrounds == 1 else 'images'}), none of them reserved now")
    say(f"  Out of it, to train and val: {_images(plan.moved_out)}")
    say(f"  Settings: {plan.fraction:.0%} of the images with Boxes, {describe_background_ratio(plan.background_ratio)}")
    if plan.label_gaps:
        say(f"  No Box in the new Test reserve: {', '.join(plan.label_gaps)}")
    if scored:
        say(f"  {len(scored)} Training {'run' if len(scored) == 1 else 'runs'} ({', '.join(scored)}) "
            f"{'was' if len(scored) == 1 else 'were'} trained under Reserve draw {pool.reserve_draw}; "
            f"jdas test will no longer score {'it' if len(scored) == 1 else 'them'}")


def _images(count: int) -> str:
    return f"{count} {'image' if count == 1 else 'images'}"
