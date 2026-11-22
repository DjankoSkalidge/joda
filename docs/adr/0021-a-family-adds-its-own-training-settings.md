# A family adds its own training settings

ADR 0007 gave every Training run the same settings (`epochs=150 patience=30 imgsz=640 batch=0.85 cache=ram`) and set no optimizer and no learning rate, so Ultralytics picks them with `optimizer=auto`. For a small Training set that gives AdamW with `lr0` about 0.002. That suits YOLO, but RT-DETR is a transformer and the RT-DETR paper trains it with AdamW at 1e-4, 20 times lower. An RT-DETR run on these defaults reached mAP50-95 0.32 by epoch 7, swung between 0.2 and 0.32 after that, and then dropped to 0 in one epoch and stayed there. That is the sign of a loss gone NaN.

So each family can now add settings of its own on top of the shared ones (`Family.own_settings`). It wins where the two name the same setting. RT-DETR adds `optimizer=AdamW lr0=0.0001 warmup_bias_lr=0.0`. YOLO adds nothing and trains as before. There are still no options: the settings are part of the family, the same way its default model is.

`warmup_bias_lr=0.0` is needed because of how `optimizer=auto` works. When it picks AdamW, it also sets `warmup_bias_lr` to 0 ("no higher than 0.01 for Adam"). Naming the optimizer skips that, so the default of 0.1 applies: for the first warmup epochs, the biases train with AdamW at up to 0.1, 1000 times `lr0`. The first RT-DETR run without it was at mAP50-95 0.032 by epoch 6, where the run on `optimizer=auto` had been at about 0.25.

- **Recorded and shown**: a run's record (`settings` in `jdas_train.json`) holds everything it trained with, its family's own settings included. `jdas train rt-detr --help` lists them, and the Dashboard's Train dialog names them under the shared settings (`/api/config` gives each family its `settings`).
- **Only for training**: test and export use only `imgsz`, which every family shares (since ADR 0024, the run's own `imgsz`).

## Considered Options

- **Settings in the Dashboard and on the command line**: every setting can be tried, but ADR 0007 chose fixed settings so that runs stay comparable and nobody has to know what `lr0` is. A wrong value fails late, after the Training set is made and the weights are downloaded.
- **Turn off AMP (`amp=False`) for RT-DETR as well**: fp16 overflows in attention are another known way to get NaN, but it makes training slower and uses more memory. Leave it out until a run on the lower learning rate still blows up.
- **One set of settings for both families, with the lower learning rate**: simpler, but YOLO would learn much more slowly than Ultralytics intends.

## Consequences

- Runs before this one recorded only the shared settings. An old RT-DETR run's `settings` has no `optimizer` or `lr0`, which is correct: it trained with `optimizer=auto`.
- RT-DETR runs are not directly comparable with RT-DETR runs from before this change.
- A later family, such as `rf-detr` with its own trainer, decides its own settings in the same place.
