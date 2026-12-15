# The Dashboard queues Training runs

Only one Training run trains or is tested at a time in a Project (ADR 0013, 0023), so a second run started from the Dashboard is refused until the first ends. Someone who wants several runs overnight, such as three model sizes, or one setting tried three ways, must come back to start each one. So the Dashboard keeps a **Train queue**: runs that `joda serve` starts one after the other, each when the one before it has ended.

- **A queued run is a Train request that waits.** The Train dialog has **Add to queue** next to **Start training**. It sends the same request (`POST /api/queue`), checked as a start is, but without the refusal while another run trains. A request that would be refused now is refused at once, not when its turn comes.
- **Its name is chosen when it is queued**, the next numbered name with the queued runs' names counted as taken. So the run is known by its name while it waits, and no other run, queued or started, may take that name.
- **The queue is in `joda serve`'s memory**, like the commands it started (ADR 0015). When `joda serve` stops, the runs that wait are gone; the run that is training goes on. Amended 2026-12-15: it was first kept in `joda_train_queue.json` in the Project.
- **`joda serve` starts the runs, only while it runs.** A thread looks every 2 seconds, and at once after each change, whether the first run that waits can start: no run trains or is tested in the Project (their locks say so, whoever started them), and the queue is not paused. That thread runs only while there is something to wait for. Then the run is checked again, as it is started, and started as the Train dialog starts one. It leaves the queue, and the queue shows it as running until its `joda train` ends.
- **A run trains on the Pool as it is when it starts**, not as it was when it was queued. This is what someone away from the Dashboard wants: images annotated meanwhile go in.
- **A run refused when its turn comes stays in the queue, with the reason, and is passed over.** This covers the Pool having changed since (a Label gone, a Box in no class of its Class map), a run folder of its name made meanwhile, and a `joda train` that refuses before it makes its run's folder (its last error line is the reason). The next run starts. Nobody is there to fix it, and one bad run should not hold up the rest. **Retry** lets it wait again; it can also be removed. If `joda train` ended without making its folder because a run was started elsewhere just before it, the run goes back to the front and waits.
- **A run that fails or crashes after it started does not stop the queue.** Its folder says how it ended, as for any run.
- **Stopping a run from the Dashboard pauses the queue**, whichever run it was. Whoever stopped it is at the Dashboard, and the next run should not start behind their back.
- **On the Dashboard**, the Models panel shows the queue above the runs while any run is in it: the runs in order, each with its name, family, model and note, **↑**/**↓** to move it, ✕ to remove it, and the reason a run was refused. **Pause** and **Resume** are there too. `GET /api/queue`, `DELETE /api/queue/{id}`, `PUT /api/queue/order`, `POST /api/queue/{id}/retry`, `POST /api/queue/pause` and `POST /api/queue/resume`.

## Considered options

- **The queue in a file in the Project**, so it outlasts `joda serve`: built first, then dropped. After a restart it came back paused, so that the GPU was never set going on its own, and someone had to be there anyway. All it saved was queuing the runs again, for a file format to keep.
- **A `joda queue` command that runs the queue in a terminal, without the Dashboard**: possible later. The Dashboard is where runs are set up, and `joda serve` is already running there.
- **Naming a run when it starts**: the queue could not show what each run will be called.
- **Stopping the queue at the first refused or failed run**: safe, but it would waste the night that the queue is for.
- **Dragging runs into order**: arrows do the same for the few runs a queue holds, and work from the keyboard.
- **Two `joda serve` on one Project** each have their own queue. Each run's own lock means only one trains at a time. Not guarded against: one Dashboard per Project is how it is used.
- **Keeping the machine awake while runs wait** (`systemd-inhibit` on Linux): left out for now. A machine that sleeps starts nothing.

## Amended

ADR 0055 makes a queued run a Training run that waits: its folder is there, with its request in `joda_train.json`. So the runs that wait outlast `joda serve`, and are paused when it starts again; only the order and the pause are in its memory. A queued run's `id` is its name. A run folder made meanwhile can no longer take its name, and whether `joda train` lost to another run is told by its exit code.
