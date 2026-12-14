# The Dashboard queues Training runs

Only one Training run trains or is tested at a time in a Project (ADR 0013, 0023), so a second run started from the Dashboard is refused until the first ends. Someone who wants several runs overnight, such as three model sizes, or one setting tried three ways, must come back to start each one. So the Dashboard keeps a **Train queue**: runs that `joda serve` starts one after the other, each when the one before it has ended.

- **A queued run is a Train request that waits.** The Train dialog has **Add to queue** next to **Start training**. It sends the same request (`POST /api/queue`), checked as a start is, but without the refusal while another run trains. A request that would be refused now is refused at once, not when its turn comes.
- **Its name is chosen when it is queued**, the next numbered name with the queued runs' names counted as taken. So the run is known by its name while it waits, its Class map is written to `class_maps/RUN.json` straight away (ADR 0051), and no other run, queued or started, may take that name. Removing a queued run deletes the Class map written for it.
- **The queue is `joda_train_queue.json` in the Project**, rewritten whole on each change and deleted when it is empty. The commands the Dashboard started are kept in its memory only (ADR 0015), but runs that wait for hours must outlast a restart of `joda serve`.
- **`joda serve` starts the runs, only while it runs.** A thread looks every 2 seconds, and at once after each change, whether the first run that waits can start: no run trains or is tested in the Project (their locks say so, whoever started them), and the queue is not paused. That thread runs only while there is something to wait for. Then the run is checked again, as it is started, and started as the Train dialog starts one. It leaves the queue, and the queue shows it as running until its `joda train` ends.
- **A run trains on the Pool as it is when it starts**, not as it was when it was queued. This is what someone away from the Dashboard wants: images annotated meanwhile go in.
- **A run refused when its turn comes stays in the queue, with the reason, and is passed over.** This covers the Pool having changed since (a Label gone, a Box in no class of its Class map), a run folder of its name made meanwhile, and a `joda train` that refuses before it makes its run's folder (its last error line is the reason). The next run starts. Nobody is there to fix it, and one bad run should not hold up the rest. **Retry** lets it wait again; it can also be removed. If `joda train` ended without making its folder because a run was started elsewhere just before it, the run goes back to the front and waits.
- **A run that fails or crashes after it started does not stop the queue.** Its folder says how it ended, as for any run.
- **Stopping a run from the Dashboard pauses the queue**, whichever run it was. Whoever stopped it is at the Dashboard, and the next run should not start behind their back.
- **A queue that waited when `joda serve` started is paused**, and `joda serve` says so. A restart never sets the GPU going on its own. **Resume** starts it. When `joda serve` ends, no next run starts. The run that is training goes on (ADR 0015), and the queue stays in its file.
- **On the Dashboard**, the Models panel shows the queue above the runs while any run is in it: the runs in order, each with its name, family, model and note, **↑**/**↓** to move it, ✕ to remove it, and the reason a run was refused. **Pause** and **Resume** are there too. `GET /api/queue`, `DELETE /api/queue/{id}`, `PUT /api/queue/order`, `POST /api/queue/{id}/retry`, `POST /api/queue/pause` and `POST /api/queue/resume`.

`joda_train_queue.json`, version 1 (ADR 0043):

```json
{
  "version": 1,
  "entries": [
    {"id": "3f2a9c1e", "name": "012-yolo26m", "queued": "2026-12-10T22:40:11", "refused": null,
     "request": {"family": "yolo", "note": "epochs 200", "options": {"epochs": 200}, "...": "as POST /api/commands/train takes"}}
  ]
}
```

## Considered options

- **The queue in the server's memory**, like the commands it starts: lost when `joda serve` stops or crashes, which is likely over a night.
- **A `joda queue` command that runs the queue in a terminal, without the Dashboard**: possible later on the same file. The Dashboard is where runs are set up, and `joda serve` is already running there.
- **Naming a run when it starts**: the queue could not show what each run will be called, and a Class map's file needs its run's name.
- **Stopping the queue at the first refused or failed run**: safe, but it would waste the night that the queue is for.
- **Starting again where it left off after a restart**: a restart is often someone at the machine doing something else with the GPU.
- **Dragging runs into order**: arrows do the same for the few runs a queue holds, and work from the keyboard.
- **Two `joda serve` on one Project** would both start runs from the file. Each run's own lock means only one trains at a time, but each server keeps its own copy of the queue. Not guarded against: one Dashboard per Project is how it is used.
- **Keeping the machine awake while runs wait** (`systemd-inhibit` on Linux): left out for now. A machine that sleeps starts nothing.
