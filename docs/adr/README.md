[Docs](../README.md) › Decisions

# Architecture decision records

Each ADR records one decision: the situation, what was decided and why, and the options that were
turned down. They are numbered in the order they were made. A later ADR can change an earlier one,
and says so; the older one is kept as history. Domain terms are defined in
[GLOSSARY.md](../../GLOSSARY.md).

| # | Decision |
|---|---|
| [0001](0001-tkinter-for-annotation-ui.md) | Tkinter + Pillow for the annotation UI |
| [0002](0002-boxes-store-label-names-not-class-ids.md) | Boxes store Label names, not class IDs |
| [0003](0003-annotation-rewrites-exif-rotated-images-in-place.md) | Annotation tool rewrites EXIF-rotated source images in place |
| [0004](0004-source-groups-from-dataset-picker-manifest.md) | Source groups come from the Pool's Manifest |
| [0005](0005-merge-renumbers-all-images.md) | Merging renumbers every image |
| [0006](0006-inspect-runs-onnx-models-on-onnxruntime.md) | Inspect runs ONNX models on ONNX Runtime, as an optional extra |
| [0007](0007-train-runs-ultralytics-through-uvx.md) | Train runs Ultralytics through uvx, one subcommand per model family |
| [0008](0008-test-reserve-in-the-metadata-file.md) | The Test reserve is decided by annotate, once per image, and recorded in the Metadata file |
| [0009](0009-video-frames-are-not-grouped.md) | Video frames are not grouped across Splits |
| [0010](0010-init-is-the-only-way-to-start-a-pool.md) | `joda init` is the only way to start a Pool, inside a Project |
| [0011](0011-merge-is-removed.md) | Merge is removed: a Project holds one Pool |
| [0012](0012-dashboard-is-a-react-front-end-on-a-python-api.md) | The Dashboard is a React front end on a Python API |
| [0013](0013-train-records-its-own-running-state.md) | A Training run records its own running state, in a lock file next to its record |
| [0014](0014-one-command-changes-a-pool-at-a-time.md) | One command changes a Pool at a time |
| [0015](0015-the-dashboard-starts-commands-as-joda-processes.md) | The Dashboard starts commands as joda processes, picks folders with a native dialog, and serves its form defaults |
| [0016](0016-a-project-log-of-annotate-and-add-to-pool.md) | annotate and add-to-pool append to a Project log, `joda_log.jsonl` |
| [0017](0017-train-on-a-subset-of-the-label-set.md) | A Training run can train on a subset of the Label set: `train --only-labels` |
| [0018](0018-a-weights-cache-per-machine.md) | Pretrained weights live in one Weights cache per machine, shared by every Project |
| [0019](0019-one-file-dropped-on-the-dashboard-is-uploaded.md) | One photo or video dropped on the Dashboard is uploaded, and recorded as `upload:<name>` |
| [0020](0020-the-dashboard-deletes-a-training-run-itself.md) | The Dashboard deletes a Training run itself |
| [0021](0021-a-family-adds-its-own-training-settings.md) | A family adds its own training settings |
| [0022](0022-a-run-records-where-f1-is-best-and-inspect-starts-there.md) | A run records where F1 is best, and inspect starts there |
| [0023](0023-joda-test-scores-runs-again-on-the-current-test-reserve.md) | joda test scores runs again on the current Test reserve |
| [0024](0024-a-run-can-change-epochs-patience-imgsz-and-batch.md) | A run can change epochs, patience, imgsz and batch |
| [0025](0025-inspect-can-show-only-the-mistakes.md) | Inspect can show only the Mistakes |
| [0026](0026-a-run-can-change-the-optimizer-and-its-learning-rates.md) | A run can change the optimizer and its learning rates |
| [0027](0027-inspect-on-the-test-reserve-as-it-is-now.md) | Inspect on the Test reserve as it is now |
| [0028](0028-a-training-run-can-leave-out-source-folders.md) | A Training run can leave out Source folders: `train --without-folders` |
| [0029](0029-inspect-can-add-predictions-from-tiles.md) | Inspect can add Predictions from tiles |
| [0030](0030-frames-of-a-video-lie-seconds-apart-up-to-a-cap.md) | Frames of a video lie seconds apart, up to a cap |
| [0031](0031-rf-detr-is-a-family-with-its-own-trainer.md) | RF-DETR is a family with its own trainer |
| [0032](0032-joda-scores-every-run-itself.md) | joda scores every run itself |
| [0033](0033-a-run-keeps-its-val-predictions-and-records-a-threshold-per-label.md) | A run keeps its val Predictions and records a threshold per Label |
| [0034](0034-annotate-can-check-an-image-for-some-labels-only.md) | Annotate can check an image for some Labels only |
| [0035](0035-reshuffle-draws-a-new-test-reserve.md) | Reshuffle draws a new Test reserve |
| [0036](0036-annotate-can-be-served-to-a-device-on-the-home-network.md) | Annotate can be served to a device on the home network |
| [0037](0037-the-test-reserve-can-hold-the-pools-own-share-of-background-images.md) | The Test reserve can hold the Pool's own share of Background images |
| [0038](0038-the-project-log-records-training-runs-reshuffles-and-deleted-runs.md) | The Project log records Training runs, Reshuffles and deleted runs |
| [0039](0039-the-dashboard-sets-the-projects-name-in-joda-project-json.md) | The Dashboard sets the Project's name in `joda_project.json` |
| [0040](0040-init-can-start-a-project-from-an-existing-dataset.md) | init can start a Project from an existing dataset |
| [0041](0041-the-dashboard-holds-inspections-itself.md) | The Dashboard holds Inspections itself |
| [0042](0042-negative-samples-are-called-background-images.md) | Negative samples are called Background images |
| [0043](0043-the-formats-start-again-at-version-1-for-the-first-release.md) | The formats start again at version 1 for the first release |
| [0044](0044-annotate-opens-a-dialog-on-the-dashboard.md) | Annotate opens a dialog on the Dashboard |
| [0045](0045-annotate-can-start-an-image-with-a-runs-suggestions.md) | Annotate can start an image with a run's Suggestions |
| [0047](0047-each-session-ui-has-three-homes.md) | Each session UI has three homes: a window, the Dashboard, a device |
| [0048](0048-a-runs-onnx-export-can-be-quantized.md) | A run's ONNX export can be quantized |
| [0049](0049-init-can-start-a-project-from-a-drawn-example.md) | init can start a Project from a drawn Example |
| [0050](0050-a-labels-boxes-can-carry-attributes.md) | A Label's Boxes can carry Attributes |
| [0051](0051-a-class-map-names-each-class-by-its-label-and-values.md) | A Class map names each class by its Label and values |
| [0052](0052-the-dashboard-queues-training-runs.md) | The Dashboard queues Training runs |
| [0053](0053-jdas-is-renamed-joda.md) | jdas is renamed joda |
| [0054](0054-a-yolo-runs-export-can-be-quantized-to-int8.md) | A YOLO run's export can be quantized to INT8, and quantizing records its progress |
| [0055](0055-a-training-runs-folder-is-made-before-it-trains.md) | A Training run's folder is made before it trains |
| [0056](0056-joda-installs-with-everything-it-needs.md) | joda installs with everything it needs |
