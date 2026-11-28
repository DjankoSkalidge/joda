# The Project log records Training runs, Reshuffles and deleted runs

Partly supersedes ADR 0016 (training runs are now logged) and ADR 0020 (a deleted run now leaves a trace).

The Dashboard's Project log was put together from three places: `jdas_log.jsonl` for annotate and add-to-pool (ADR 0016), each run's `jdas_train.json` for Training runs, and the commands the server remembers for the rest. That had two gaps. A Reshuffle was written to the log file (ADR 0035), but the Dashboard read only annotate and add-to-pool lines, so a Reshuffle showed up only while the server remembered starting it, and one run in a terminal never showed up. And deleting a run (ADR 0020) took its record with it, so the run disappeared from the history as if it had never been trained. Now `jdas_log.jsonl` is the one place the log reads what happened. The server's own commands are still added while they run, when they fail, and for those that are not logged (inspect, test).

## The new events

- **`reshuffle`**: the new Reserve draw, its settings, and how many images moved into and out of the Test reserve. It now has `started` and `ended` like every other event; a line written before this uses `date`, which is read as `started`.
- **`train-started`**, when the run's record is first written, and **`train`**, when train ends however it ends (the same moment the record gets `ended`). Both name the run (`run`), its `started`, command, family, model and note. The end line adds how it ended (`state`: finished, stopped or failed; `stopped_during`), why it failed, and its own test's Split and mAP50-95.
- **`delete-run`**, written by the server once the run's folder is out of the list: the run, its family, model and note, when it trained (`trained`), its state then, and its newest test's mAP50-95.

A line is written for a run only when its runs folder is a Project's `runs/`, which is the one the Dashboard lists. A run trained into another folder (`jdas train FOLDER RUNS`) is not logged.

## A run that is running, or crashed

Training takes hours, so a run has to show while it trains, also when it was started in a terminal. That is why it gets a line when it starts as well as when it ends. The Dashboard pairs the two by the run's name and `started` and serves one `train` event. A start line with no end line is a run that is running while someone holds its lock (`jdas_train.lock`, ADR 0013), and one that crashed otherwise (killed, or the machine went down), also when its folder has been deleted since.

## What the log does not take from the runs' records

The score in a `train` line is the run's own test's, as it ended. A later `jdas test` (ADR 0023) changes the run's record, not its line in the log; the Models panel keeps reading the records and shows the newest scores. The log says what happened when, and a run's newest score is not part of that.

## Considered Options

- **Keep reading Training runs from their records**: no copy of a run's facts in a second file (ADR 0010), but a deleted run leaves no history, and the log keeps two sources to merge. A line in the log records that something happened, which the record does not; the record stays the source for what the run is now.
- **One line when train ends, as annotate and add-to-pool do**: simpler, but a run started in a terminal would not show until it ended, hours later, and a crashed run would never show.
- **Backfill a `train` line for each run trained before this change**: older runs would stay in the log, but jdas would write lines for things it did not see happen, with times taken from records. As with annotate in ADR 0016, the log starts now: runs from before it are in the Models panel and not in the log.

## Consequences

- The server now writes to the Project log, but only to record a change it made to the Project (deleting a run), as a command would. It still stores nothing of its own there (ADR 0012).
- Two train commands can run in different runs folders of the same Project only if one of them is not `runs/`, which is not logged, so two `train` lines are never appended at once to the same log by two runs. Appends are a single `O_APPEND` write in any case.
- `jdas test` and `inspect` are not logged: they change no image, Annotation or Training set.
- Deleting `jdas_log.jsonl` still loses only history, though it is now the only place a deleted run is remembered.
