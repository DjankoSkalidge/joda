# Inspect on the Test reserve as it is now

Inspecting a run "on the Test reserve" opened the run's own copy, `runs/NNN/training_set/images/test`, with the YOLO label files written when it was trained. Fixing a Box in the Pool does not change that copy, so after re-annotating the Mistakes an Inspection had found, the same Mistakes showed again, while `joda test` (ADR 0023), which builds its copy from the Pool each time, scored the model higher on the fixed Boxes. The Inspection and the scores were about different Boxes.

The Pool's Metadata file is the one source of truth, so `joda inspect` takes `--test-reserve`: on a Pool, only the images of `structure.test_split` for the model's Labels, the images `joda test` scores, with their Ground Truth from the Metadata file as it is now. Nothing is copied or written; inspect stays read-only.

The Dashboard offers both, as `on: test` (the run's test Split, as trained) and `on: test_reserve` (the Pool with `--test-reserve`). They differ only once the Test reserve's fingerprint (ADR 0008) differs from the one the run was trained with, so only then does the run show two buttons, "Inspect the Test reserve (now)" first; otherwise it shows one. A run not trained from the Project's Pool (`from_pool` false: a Training set made elsewhere) has only its test Split.

- **Mistakes judge the model's Labels only**: the Pool holds Boxes of every Label, a run with `--only-labels` (ADR 0017) knows some. An image is judged once it is checked for the model's Labels, is a Background image when it has no Boxes of them, and Boxes of other Labels are shown but not counted as missed. A run's own copy never had them, so this only shows on a Pool.

## Considered Options

- **Open the newest `joda test` copy** (`runs/NNN/tests/<time>/training_set`): no new flag, but it is out of date as soon as another Box is fixed, and there is none until the run is tested again.
- **Build a fresh copy for each Inspection**: what `joda test` does, but it writes into the run's folder for a read-only look, and the Pool already has every Box inspect needs.
- **Replace the old button**: the as-trained copy is still what explains the run's own test scores, so it stays.

## Consequences

- `joda inspect` loads the model before it picks the images, since `--test-reserve` needs its Labels. Refusals that need no model (no Pool, no Ground Truth) still come first.
- `RunDetail` has `from_pool`; `InspectRequest.on` has `test_reserve`.
