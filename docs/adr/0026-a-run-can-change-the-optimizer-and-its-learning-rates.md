# A run can change the optimizer and its learning rates

ADR 0024 let a run change four settings. The next ones worth trying are the optimizer and the learning rate it starts and ends at (`lr0`, `lrf`), and `weight_decay`, which holds back overfitting on a small Pool. Each of the four settings took a hand-written `--flag`, a field in `TrainRequest`, a line in `train_args` and an input in the Train dialog, so the next four would have cost four more of each.

So the settings one run may change are one table, `train.OPTIONS`: each `Option` has its key, its kind (whole number, number, batch or choice), its limits, its help and Ultralytics' own default. The CLI makes a `--flag` per row (`--weight-decay` for `weight_decay`), `check_option` checks a value against its row, `GET /api/config` sends the table (`train.options`), and the Train dialog draws a field per row. `TrainRequest` takes them as one `options` map. Adding a setting is one more `Option`, plus its tests.

New settings: `optimizer` (`auto`, `SGD`, `AdamW`, `Adam`), `lr0` (above 0, at most 1), `lrf` (above 0, at most 1) and `weight_decay` (0 to 0.1).

- **lr0 needs an optimizer**: with `optimizer=auto`, Ultralytics picks the learning rate itself and ignores `lr0`, with only a warning in its log. A run that sets `lr0` with `auto` is refused before anything starts; a run that chooses `auto` on a family with its own `lr0` (RT-DETR) drops that `lr0`, so the record does not claim a rate it never trained at. The Train dialog greys out the field while the optimizer is `auto`.
- **Adam warms the biases from 0**: `auto` also sets `warmup_bias_lr=0` when it picks AdamW (ADR 0021). Choosing `AdamW` or `Adam` sets it too, unless the family sets it already, so naming the optimizer that `auto` would have picked changes nothing else.
- **One check**: `run_settings` does the checks across settings, for the CLI and for the Dashboard before it starts the command. Every value is still checked before the Training set is made, which was ADR 0024's reason against passing any Ultralytics setting.

## Considered Options

- **Four more hand-written flags and fields**: no new structure, but every later setting costs the same again in four places that must agree.
- **Pass any Ultralytics setting** (`--set key=value`): turned down again, for ADR 0024's reasons.

## Consequences

- `TrainRequest`'s `epochs`, `patience`, `imgsz` and `batch` moved into `options`; a request that still sends them outside is refused (422), not silently trained with the defaults.
- A bad value from the Dashboard is now always a 400 from the same check as the CLI, where some were 422 from Pydantic before.
