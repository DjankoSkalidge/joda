# A Training run records its own running state, in a lock file next to its record

The Dashboard (ADR 0012) starts `joda train` and follows it, but stores nothing of its own, and a run started in a terminal must show up there too. So `train` records its own state in the run's folder, and the Dashboard only reads it. Only `train` does this: it is the one command that runs for long, while `annotate` and `inspect` are windows someone is sitting at, and `init` and `add-to-pool` are done in seconds.

While a Training run trains, tests and exports, `train` holds an exclusive `flock` on `joda_train.lock` in the run folder. The file holds the pid, the start time and the command line; the lock is passed down to the Ultralytics process, so it lasts until both have exited. `train` deletes the file when it ends, also when it fails with an error. A new lock file is made under a temporary name, locked and filled in, and only then linked into place, so nobody ever sees one that is not locked yet. Since the operating system drops a lock when its process dies, however it dies, the Dashboard can tell every state from the folder:

| In the run folder | State |
|---|---|
| `joda_train.lock`, locked | running |
| `joda_train.json` with test scores (`metrics.overall`) | finished (also when `stopped_during: "export"`: tested, not exported) |
| `joda_train.json` with `interrupted: true` (stopped while training) or `stopped_during: "test"` | stopped |
| `joda_train.json` without test scores, not stopped | failed; `error` says why |
| neither (died in its first seconds, while writing its Training set) | failed |
| `joda_train.lock`, not locked | crashed (killed, or the machine went down) |

`joda_train.json` is written as soon as the run's Training set is in place and before training starts, with everything known by then: the command, note, model, Training set, test fingerprint and settings (so the planned epochs). Every step then updates it: `interrupted`, the scores, the ONNX path, `stopped_during`. When `train` ends, however it ends, it records `ended`, and `error` when it failed, so the reason is there for a run started in a terminal too, which has no log. `date` is when training started. The record never says whether the run is still running; only the lock does, so a killed run cannot claim to be running forever.

Only one Training run trains at a time in a Project: `train` refuses while another run in the same runs folder holds its lock.

Anyone may ask who holds a lock at any moment (`holder_of`, which the Dashboard calls on every poll). Asking takes the lock shared for a moment, so a command taking a lock tries for 0.2 s before it gives up; otherwise polling would make commands refuse.

## Stopping from the Dashboard

The Dashboard always starts `train` with `-y`, in a process group of its own, so no question waits for a terminal, and offers two ways to stop:

- **SIGINT to the process group, stop and test**: what Ctrl+C sends in a terminal. Ultralytics saves its weights, and the best model so far is tested and exported.
- **SIGTERM to the `train` process alone, stop without testing**: honoured at every step of the run. Before training it ends the run without a model; between steps it is noted and acted on at the next one, so no file is left half written; while testing or exporting it stops that step and records `stopped_during`. While Ultralytics trains, `train` sends SIGINT to its Ultralytics process (`uvx` hands it on), so the weights are still saved, records the run as stopped, and skips testing and exporting. `best.pt` is kept. Sent to the whole group, SIGTERM would reach Ultralytics too, which would then be killed instead of stopping.

Neither deletes anything; deleting a Training run is a step of its own (ADR 0020).

## The log

When its output is not a terminal, `train` writes it, Ultralytics' output included, to `joda_train.log` in the run folder. In a terminal it is left alone, because Ultralytics draws its progress bars only on a terminal. The log stays with the run, like `results.csv`. Training progress is read from `results.csv`, which Ultralytics writes either way. Errors from before the run folder exists, such as a `--name` that is taken, reach the Dashboard as the process's exit code and stderr.

## Considered Options

- **The Dashboard keeps a table of the jobs it started**: simple, but lost when the server restarts, blind to runs started in a terminal, and it would make the Dashboard store something.
- **A `state` field in `joda_train.json`**: one file fewer, but a run killed mid-training would say `running` forever, and every reader of the record would have to allow for a half-written run.
- **Check whether a stored pid is still alive**: works on any OS, but pids are reused, so a crashed run can look alive.
- **One Training run per machine** (the GPU is shared): needs a lock outside every Project; two runs fighting over one GPU is noticed soon enough.
- **"Stop and discard" deletes the run folder**: the Dashboard would be deleting Project files, which ADR 0012 rules out, and the weights would be gone for good. (ADR 0020 later lets the Dashboard delete a run that is not running, as a step of its own: ADR 0012 says the Dashboard stores nothing, not that it never deletes.)

## Consequences

- joda needs `fcntl`, so it runs on Linux and macOS, not Windows.
- Projects must be on a local disk (or modern NFS): on SMB/CIFS shares `flock` can quietly lock nothing.
- A record no longer means there is a model: a run that failed before its first epoch has a record with `error` and no `weights/best.pt`.
- Runs from before this change have no `ended` or `error`, and their `date` is when training ended, not when it started.
- The `joda_` prefix tells joda's files in a run folder apart from Ultralytics' own (`results.csv`, `args.yaml`, `weights/`).

## Amended

ADR 0055 creates a run before it is started. A record with a `request` and no `date` is a run that is **waiting**; this is looked at after the lock and before the rest of the table. `date`, the command and the settings are written before the Training set, not after.
