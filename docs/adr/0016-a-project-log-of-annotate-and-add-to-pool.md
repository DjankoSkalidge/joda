# annotate and add-to-pool append to a Project log, `jdas_log.jsonl`

Partly superseded by ADR 0038: Reshuffles, Training runs and deleted runs are logged too, and the Dashboard reads Training runs for the log from it instead of from their records.

The Dashboard's log should say "annotated 37 pictures" and "added 100 pictures to the Pool", also for sessions run in a terminal. Nothing in a Project records that: the Metadata file holds what is annotated, not when, and the Manifest holds where each picture came from, with a header per run, but only for add-to-pool and in a format made for add-to-pool. So `annotate` and `add-to-pool` each append one line to `jdas_log.jsonl` in the Project's root when they end, and the Dashboard reads it (`GET /api/log`).

Each line is one JSON object, an **event**: what ran, when it started and ended, its command line, and what it did.

- `annotate`: how many images were saved with Boxes, saved as Background images, Discarded and Skipped, and the Labels it added (`--labels`). A session that only Skipped, and added no Labels, changed nothing and writes no line.
- `add-to-pool`: the source folder, how many pictures were wanted and written, and the seed; with `error` when it stopped with an error after it started picking, since the pictures written by then stay in the Pool.

The line is written when the command ends, however it ends (Ctrl+C, an error, closing the window), so it holds the counts at that moment. Writing it never makes a command fail: a log that cannot be written is a warning.

Only Pools in a Project get a log; a Pool from before Projects (ADR 0010) has no Project root to put it in, and its commands work as before. Training runs are not logged here: each has its own record (ADR 0013), which the Dashboard already reads.

## Considered Options

- **The server counts the Pool before and after a command it started**: no file, but blind to everything run in a terminal, and lost when the server stops.
- **Read add-to-pool's runs from the Manifest's headers**: no new file for add-to-pool, but annotate would still need one, and two sources for one log is two parsers to keep. The Manifest stays as it is: it is what add-to-pool reads so it never picks a source twice.
- **A timestamp per Annotation in the Metadata file**: finer, but it changes the single source of truth's format for a view of history, and still says nothing about add-to-pool.
- **One JSON array in `jdas_log.json`**: every append would rewrite the whole file. JSON Lines is appended to with one write, and a damaged line costs only that line.

## Consequences

- A Project has one more file of jdas's own. It is not a second copy of anything (ADR 0010): it records what happened, which no other file does.
- The commands that append are the ones that change the Pool, which hold the Pool's lock (ADR 0014), so two never append at once.
- Sessions from before this change are not in the log.
- The log only grows; at one line per session it stays small. Deleting it loses history and nothing else.
