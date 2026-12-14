# joda test scores runs again on the current Test reserve

A Training run is tested once, when it is trained, on the Test reserve of that moment. The reserve grows as images are annotated, and reserved images can have their Boxes fixed, so runs trained at different times are scored on different test Splits. ADR 0008 recorded a fingerprint of each test Split so this shows, and said the old model must first be scored again on the current test Split, but there was no way to do that.

`joda test PROJECT RUN ...` (or `--all`) does it. For each run it builds the current test Split for the Labels the run trained on, in the order of its record (they are its class IDs; a run trained on `cat` only is tested on cat Boxes only), skips the run when it was already tested on that fingerprint with a Confidence threshold, and otherwise tests `best.pt` with the same snippet `train` tests with (ADR 0007), so F1 and the threshold come along (ADR 0022).

- **Added, never replaced**: each test is appended to the run's record under `tests`, with its date, command, fingerprint, image count, scores and threshold. `metrics` stays the run's own test, from when it was trained. The history shows how one model scores as the Test reserve grows, and costs little.
- **Kept in the run's folder**: the test's Training set (hard links, like the run's own) and Ultralytics' output go to `tests/<date>-<fingerprint>/`. The Training set is exactly what was tested, and deleting the run deletes it.
- **One GPU job at a time**: the command holds its own lock, `joda_test.lock`, in the run's folder while it tests that run. It is a separate lock from `joda_train.lock` because that one means "training" to every reader (ADR 0013). `joda test` refuses while a run trains or is tested, and `train` refuses while a run is tested: both use the GPU, and training takes 85% of its memory. Deleting a run takes both locks, so a run is never deleted mid-test.
- **The Test reserve must be decided**: like `train`, it refuses while annotated images are not decided for the Test reserve.
- **Ultralytics wants train and val**: the test-only Training set's `data.yaml` names `images/test` for both. Nothing trains on it.

## In the Dashboard

- A run shows its **newest** test's scores, with its other tests listed under them. When the newest test is on an older Test reserve, or has no threshold, **Test on the current Test reserve** starts `joda test` for it. The run shows *testing* while that runs.
- **Compare runs** uses, for each run, its test on the newest test set all the compared runs have a test on. Only when there is none does it use each run's newest test and warn. The warning then offers to test the runs that are behind. Runs with different Label sets never share a fingerprint, so for them it says that only a shared Label's scores compare.
- **inspect** starts at the threshold of the newest test that has one.

## Considered Options

- **Replace the run's scores with the new test's**: simpler, but the record would no longer say how the run scored when it was made, and a run tested on a small early reserve would look as if it never had.
- **Version the Test reserve** (named, frozen snapshots): not needed yet. The fingerprint already says whether two tests used the same test Split, and the dates of the tests order them. Versions would matter for scoring on an *older* test set, or for freezing the reserve, and once testing again is cheap a growing reserve is better: more test images give steadier scores.
- **Test on the CPU while another run trains**: possible, but slow, and the two would still compete for the disk and the Pool's images. Refusing is simpler and says why.
- **Use `joda_train.lock` while testing**: one lock fewer, but the Dashboard and `train` read it as "training", so the run would show as running and Stop would point at the wrong command.

## Consequences

- A run's scores in the Dashboard can change after it has finished: to its newest test. The record keeps every test, and the run's detail lists them.
- `tests/` folders accumulate in a run's folder, one per test; their Training sets are hard links, so they take little space.
- A run whose Labels the Pool no longer has cannot be tested again.
