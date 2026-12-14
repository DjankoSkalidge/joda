# Reshuffle draws a new Test reserve

ADR 0008 decides each image for the Test reserve once, for good, so that every Training run is scored on the same images. That holds the test set still, but not the person annotating it: inspecting a run on the Test reserve (ADR 0027) shows its Mistakes there, and fixing the Boxes the model gets wrong, or changing one's mind about how to draw them after looking at those images, fits the reserve to what one has learned from it. After a while its scores flatter the model and the annotator alike. A reserve one has not studied is the cure, so `joda reshuffle PROJECT` draws a new one from the images that are not reserved now. This changes ADR 0008's "never changes" into "never changes within a Reserve draw".

## The draw

- **From the images not reserved now.** The new reserve takes exactly `fraction` × the annotated images with Boxes, at random from those not currently reserved, and then the Background images its Background ratio asks for (`background_ratio / (1 − background_ratio)` × the images with Boxes it took, rounded), at random from the Background images not currently reserved. Discarded and unannotated images are not drawn. The old reserve becomes "not reserved" and goes to train and val, where its carefully drawn Boxes help the model learn. Images reserved in an earlier draw can be drawn again: only the current reserve is left out.
- **All at once, with exact counts.** Annotate decides one image at a time and has to steer towards the target (ADR 0008); a reshuffle sees every image at once and needs no steering, so the order caveat does not apply to it. It does not stratify by Label: an image holding several Labels makes that a puzzle without a clean answer. A Label with no Box in the new reserve is named, as Label gaps are when a Training set is built.
- **Later images are decided as before**, one by one by annotate, counted against the new reserve.
- **New settings may come with it**: `--reserve F` and `--reserve-backgrounds R` set a new fraction and Background ratio, which ADR 0008 otherwise fixes once an image is decided. Without them, the current ones are kept.
- **Refused when it cannot be drawn**: when fewer images with Boxes, or Background images, are not reserved than the draw needs, it refuses and names the highest `--reserve`, or `--reserve-backgrounds`, that it could draw.
- **No re-check.** The new reserve's Boxes are as they were drawn, older habits and all; they are brought up to date as the annotator comes across them, not in a session of their own.

## Reserve draws

Every reshuffle starts a new **Reserve draw**, numbered from 1. The Metadata file records the current draw's number and date, and keeps each earlier draw: its number, date, settings and reserved images. Nothing reads the earlier draws yet; keeping them is cheap, and a reshuffle would otherwise lose them for good.

A Training set built from the Pool records the draw in `joda_structure.json`, and a Training run copies it into its record (`reserve_draw`). A run or Training set that does not say counts as draw 1: every run before this ADR was trained on draw 1.

## Runs from an earlier draw

Each of them trained on some of the new reserve's images, so scoring it on them would flatter it: the leak ADR 0008 was written against. So:

- **`joda test` refuses a run from an earlier draw** when it is named, and `joda test --all` skips such runs and lists them, so one old run does not make `--all` fail ever after.
- **Their own scores stay** in their records and in the Dashboard: they say how the run scored on its own draw.
- **inspect stays allowed**, also on the Test reserve as it is now (`--test-reserve`): looking at a model's Predictions is not scoring it.
- **The Dashboard** shows each run's draw, flags runs from an earlier draw in Compare runs as not comparable with the others, and does not offer to test them again. After a reshuffle, the Train Nudge says that no model has been trained on the new draw yet, instead of counting Annotations since the newest run.

## Locking

`reshuffle` changes the Pool, so it holds the Pool lock like annotate and add-to-pool (ADR 0014), and refuses while either has the Pool open. It also refuses while a run trains or is tested: their Training sets were built from the reserve it is about to replace. `train` takes no lock and is not refused by a reshuffle that starts after it; every write of the Metadata file is atomic and the draw is in the same file as the reserve, so a run always records the draw it was built from.

## Asking first

A reshuffle cannot be undone, so it says what it will do before it does it: how many images go into and out of the Test reserve, its settings, the Label gaps, and how many runs will no longer be scored again. It then asks to go on, unless given `-y`; without a terminal to ask, it refuses and says to pass `-y`. The Project log records a `reshuffle` event.

## The Metadata file

A Pool that was never reshuffled keeps writing version 2, exactly as before, so an older joda can still read it. The first reshuffle writes version 3, which adds `draw`, `drawn` and `earlier_draws` to `test_reserve`; an older joda refuses a version 3 file instead of rewriting it without them, which would quietly put every run back on draw 1. (Since ADR 0042 every Pool is written in version 5.)

## Considered Options

- **Draw from all annotated images, the current reserve included**: some of the studied images would stay in test, which is what the reshuffle is meant to undo.
- **Never draw an image that was ever reserved**: the Pool would run out of fresh images after a few reshuffles, and leaving out only the current reserve is enough to get one that has not been studied.
- **Re-check the new reserve in annotate before it counts**: consistent Boxes, but a session over hundreds of images before the next run; the Boxes get updated as one works anyway.
- **Score earlier runs on the new reserve, with a warning**: the warning scrolls away and the flattering score stays in Compare runs.
- **Score earlier runs that happen not to overlap the new reserve**: possible from their `training_set/` folders, but nearly every run overlaps, and runs trained from a Training set folder made elsewhere cannot be checked at all.
- **Lock the Pool in `train` too**: closes a race that does no harm (above), and would stop a run from starting while annotate is open, which works today.
- **Bump the Metadata file to version 3 at once**: simpler, but every Pool an updated joda opens would become unreadable to an older one, for a feature most Pools never use.

## Consequences

- The fingerprint (ADR 0008) still tells tests within a draw apart; the draw number tells the eras apart. Scores compare only when both match.
- After a reshuffle, Compare runs has nothing to compare until runs are trained on the new draw.
- `reserve_draw` is a new field in `joda_structure.json`, `joda_train.json` and the Dashboard's API.
