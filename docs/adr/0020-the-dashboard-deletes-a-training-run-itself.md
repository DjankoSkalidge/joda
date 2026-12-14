# The Dashboard deletes a Training run itself

Runs pile up: failed first tries, runs on a wrong setting, runs nobody wants to compare with any more. The Models panel lets each open run be deleted: **Delete run**, then an inline confirmation that its weights, Training set and scores are deleted and cannot be restored. The page sends `DELETE /api/runs/{name}` and the server deletes the run's folder itself. It does not start a joda command for it.

ADR 0013 rejected "stop and discard" partly because "the Dashboard would be deleting Project files, which ADR 0012 rules out". ADR 0012 itself says only that the Dashboard *stores* nothing of its own: the Project folder stays the only source of truth. Deleting a run stores nothing; it takes a run out of that source of truth, on purpose, after a confirmation. And the server already acts on a run directly, without a command, where the act is small and needs no window: stopping a run (ADR 0015). Deleting is the same kind of act. ADR 0013's other reason still holds: stopping never deletes, and deleting is a step of its own.

- **Only a run that is not running**: the server takes the run's own lock (`joda_train.lock`, ADR 0013) while it renames the folder to a hidden name in `runs/` (`.deleting-<name>-<random>`), then deletes the hidden folder. A running run holds that lock, so the answer is `409` ("stop it first"), and the page disables the button while a run trains. A crashed run's lock file is not locked and does not stand in the way. Readers skip folders whose name starts with a dot, so no one ever lists half a deleted run.
- **The whole folder, nothing outside it**: weights, the run's own Training set, its log, results and record. A Training set made elsewhere, which the record only names, is left alone.
- **No trace**: superseded by ADR 0038, which adds a `delete-run` line to the Project log saying what the run was. Before that: nothing outside a run's folder refers to it. The Metadata file, the Project log (ADR 0016) and the Weights cache (ADR 0018) never name runs. So nothing is left behind, and that has consequences, listed below.
- **Runs trained from it are named, not protected**: a run whose `pretrained` (or, before ADR 0018, `model`) points into the folder is listed in the run's detail (`trained_from_it`), and the confirmation names it. The delete still goes ahead: that run's record keeps the path and the sha256 of what it started from.
- **No body, still only from this page**: a `DELETE` has no JSON body to send, so it is the one request that changes something without `Content-Type: application/json`. It still needs the `Origin` check and `X-Joda: 1`. No form or `no-cors` request can send a `DELETE` at all; another page would need a CORS preflight, which the server never approves (ADR 0015).

## Considered Options

- **A `joda delete-run` command that the Dashboard starts** (ADR 0015's way for the other buttons): the same in a terminal, but there `rm -r runs/<name>` already does it; the command would add only the lock check, which the server makes as well. It would also turn a request answered at once (`204`, `409`, `404`) into a Command to follow.
- **Move the run to a trash folder in the Project**: a deleted run could be restored, but the space is not freed until the trash is emptied, and that is one more place in a Project to explain.
- **Keep run numbers rising after a delete** (leave a tombstone, or record the highest number): a deleted `007-…` would never come back as a different run, but it would leave a trace, which deleting is meant not to do.
- **Refuse to delete a run other runs were trained from**: protects their starting weights, but the record's hash already says what they were, and a run someone wants gone would then stay.

## Consequences

- The Dashboard now writes to a Project in one way: deleting a run folder. Everything else it changes, it changes through a joda command.
- Deleting the newest run makes its number free: `next_run_name` numbers on from the highest folder left, so the next run takes the number again.
- The Train Nudge counts from the newest run with a model that is left, so deleting the newest one can bring the Nudge back, counting from an older run.
- The server's Command records (in memory, ADR 0015) may still name a deleted run until the server stops.
- A delete that fails part-way (a file that cannot be removed) leaves a hidden `.deleting-…` folder in `runs/` and says so. The run is no longer listed; the folder can be removed by hand.
