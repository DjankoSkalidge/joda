# A run can change epochs, patience, imgsz and batch

ADR 0007 gave every Training run the same settings, with no options, so runs stay comparable and nobody has to know Ultralytics' settings. ADR 0021 let a family add its own. With RT-DETR training well, the next gains are in four settings that depend on the Pool and the GPU more than on the family: how long to train (`epochs`), when to stop early (`patience`; RT-DETR's val scores jump around more than YOLO's), the image size (`imgsz`; larger finds smaller objects), and the batch (`batch`; bigger models need a smaller one).

So `jdas train` takes `--epochs`, `--patience`, `--imgsz` and `--batch`, and the Train dialog has a field for each under Advanced, with the default as its placeholder. They change only those four settings, for that run only; everything else stays fixed (`train.OPTIONS`).

- **Checked before anything starts**: epochs and patience are 1 or more; imgsz is a multiple of 32 (every model's largest stride; Ultralytics would round other sizes, so the record would not say what it trained at) and at least 32; batch is a whole number of images, or between 0 and 1 the share of GPU memory to fill, as Ultralytics' AutoBatch takes it. The CLI refuses a bad value as an argument error, and the Dashboard before it starts the command. One check (`train.check_option`) serves both.
- **Recorded**: the run's `settings` holds what it trained with, the changed values included, so Compare runs lists them under what differed.
- **imgsz is the run's, after training too**: a model trained at 960 must be tested and exported at 960, so the test step, the ONNX export and every later `jdas test` (ADR 0023) use the run's recorded `imgsz` (`train.imgsz_of`). Records from before this have 640, which is what they trained at. inspect reads the input size from the ONNX file, so it follows.

## Considered Options

- **Pass any Ultralytics setting** (`--set lr0=0.001`): the most freedom, but a typo or a bad value fails late, after the Training set is made and the weights are downloaded, and ADR 0007's reasons for fixed settings still hold for the rest.
- **Leave them fixed and edit `SETTINGS` to try something**: what we did so far; it changes every later run, and nothing records that it was an experiment.

## Consequences

- Runs with different settings are still comparable on test scores, as long as they share a test fingerprint (ADR 0008). The settings explain a difference; they do not stop a comparison.
- `Trainer.evaluate` and `Trainer.export` take the image size; the fake trainers in the tests do too.
