# A Training run's folder is made before it trains

`joda train` made a run's folder and trained in it at once. So whatever a run needed before that moment had no place: the Train queue (ADR 0052) kept its runs in memory, and a Class map from the Dashboard (ADR 0051) went over the command line as JSON. The Dashboard turned its request into flags, which `joda train` turned back, and both checked them.

Now a run is **created** first, as a folder with a `joda_train.json` that holds its **request**, and **started** second.

- **The request is in the record**, under `request`: the family, model, Pool options, classes and training settings as they were asked, where null is "the default" as it is when the run starts. Nothing changes it once the run has started; what it turned into is in `settings`, `classes`, `structure_seed` and the rest, as before. `folder` in it is null for the Pool beside the runs folder. Paths in it are absolute, because another process reads it.
- **A run waits** while its record has a `request` and no `date`, which is when it started. `queued` is when it was created, and `refused` is why it could not start when its turn came. A run from before this change has no `request`, so it is never taken for a waiting one, and nothing is converted.
- **`joda train --run FOLDER [-y]`** starts a run that waits. It takes the run's lock, reads the record again, looks whether another run trains, divides the Pool as it is now, and writes `date`. From there on the run has started: the Project log has its `train-started` line, and an error, also one while its Training set is written, makes it a failed run. An error before that is recorded as `refused`, and the run still waits.
- **When another run trains, `--run` exits with code 75** (`EXIT_BUSY`) and changes nothing. The Train queue lets that run have its turn again. A run whose `joda train` ended before it started in any other way is passed over with the reason, or one that cannot start would be started every 2 seconds.
- **`joda train FAMILY FOLDER` does both at once**, and behaves as it did. It divides the Pool before it makes the folder, so a mistake in a flag leaves nothing behind. It takes the lock before it writes the record, and deletes the folder if it does not get to start, so the queue never sees it wait.
- **The Train queue is the runs that wait.** Queuing creates a run, and its folder takes its name. Removing one deletes its folder, and the Project log says nothing, as it never trained. **Start training** goes through the queue too: it creates a run and starts it ahead of the others. What the first check refuses stays in the dialog and leaves nothing behind.
- **After `joda serve` starts again, the waiting runs are there, paused**, in the order they were queued. ADR 0052 dropped a queue that outlasts `joda serve`, as not worth a file format of its own. The folders now give it without one. The order made with the arrows is still in memory only.
- **Whoever changes a waiting run's record holds its lock**: Retry, Remove and the queue's refusals. They rewrite the whole record, and would otherwise wipe the `date` of a run started at that moment.
- **Waiting runs are shown in the queue only**: not in the run list, the Nudge, Compare runs or `joda test --all`.

## Amends

- **ADR 0013**: `waiting` is a state, after the two its lock tells and before the others. The record is written when the run is created, and again as it starts, before the Training set is written. So an image annotated while the Training set is written now counts for the Nudge, where it was missed.
- **ADR 0015**: the Dashboard makes the run's folder itself, and passes `--run` instead of flags.
- **ADR 0051**: `--class-map JSON` is gone; the request holds the map. `--classes-file` stays, and its map is copied into the request.
- **ADR 0052**: the queue is the waiting runs on disk, not entries in memory.

## Considered options

- **The request in a file of its own**: every reader of a run would have two files to put together.
- **The queue's order on disk too**: a place number in every record, rewritten on each move, for an order that is made once.
- **Cleaning up waiting runs when `joda serve` stops or starts**: more work than showing them, and it deletes what someone set up.
- **Keeping the flags in `command`, so that it repeats the run**: a Dashboard run's `command` is now `joda train --run …`, which cannot be used again. Copying its `request` is what repeats a run, and nothing offers that yet.

## Consequences

- Two `joda serve` on one Project share the waiting runs, each with its own order and pause: pausing one does not stop the other. A run's lock still means that it is trained once.
- A run killed between taking its lock and writing its `date` shows as crashed, not waiting.
- A default that changes while a run waits, such as by updating joda, changes the run.
- The Project can be moved while runs wait. A model given as a file cannot: the run is refused, with the path.
