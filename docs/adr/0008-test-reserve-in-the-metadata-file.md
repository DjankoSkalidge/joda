# The Test reserve is decided by annotate, once per image, and recorded in the Metadata file

`structure` used to shuffle all usable images on every run and divide them anew, so once the Pool had grown, the same seed gave a different test Split. A former train image could end up in test, which flatters the new model, and the old model could not be scored fairly on the new test Split, since it had trained on part of it. That made "did this change help?" unanswerable. So each image is now reserved for Test or not exactly once: the first time its Annotation is saved. The decision is recorded either way in the Pool's Metadata file and never changes. The test Split of every Training set is exactly the Test reserve; train and val are drawn afresh each run from the images that are not reserved.

Annotate makes the decision because it is the command that writes Annotations: the Test reserve is a fact about the Pool, so it belongs with the Pool's other facts, and it exists from the moment an image is annotated. Commands that build a Training set (`structure`, `train`) only read the Pool. They refuse while an annotated image is undecided, which only happens in a Pool from before the Test reserve or from merge; annotate decides those when it starts.

## How an image is decided

- **Images with Boxes** are reserved at random with chance `fraction` (default 10%), but forced so the reserve is never 2 or more behind `fraction` × the decided images with Boxes, nor more than 1 ahead. Random choice avoids following a pattern in file names, such as every tenth photo of a shoot; the forcing keeps small Pools on target.
- **Background images** are reserved against the reserve's own `background_ratio` (default 10%). Their target is counted from the reserve the images with Boxes are expected to give, and is at least 1, so Background images annotated before any image with Boxes still have a chance of being reserved.
- **The order caveat.** If many Background images are annotated before the images with Boxes, most of them are decided while the reserve still needs few, and it can end up short. Building a Training set warns about that; Background images annotated later are reserved until the reserve has caught up.

## Two Background ratios

The reserve's `background_ratio` is a setting of the Pool (later set by `init`), separate from `--backgrounds` for train and val:

- **The reserve's ratio describes the world the model will be used in.** The test Split must be the same for every run, so a run cannot trim it to its own ratio. It should hold about the share of empty pictures the model will meet in use, or the test scores misjudge its false alarms.
- **`--backgrounds` is a training setting.** Two runs with different `--backgrounds` are still scored on the same test Split, so the comparison between them is fair.

## Considered Options

- **Decide when a Training set is built**: the first version did this. It made a training command write the Pool's test decisions, and the reserve did not exist until something was trained.
- **Decide in one go when annotating is done**: sessions usually end partway, so there is no "done" moment.
- **Decide every tenth image**: predictable, but the reserve would follow any pattern in the file names.
- **Record only the reserved images**: smaller, but an image decided "not reserved" would look the same as one never decided.
- **Decide from a hash of the file name**: no stored state, but `merge` renumbers every image (ADR 0005), which would reshuffle the reserve.
- **Record it in the Manifest**: the Manifest belongs to add-to-pool, and a Pool filled by hand has none.
- **A separate `Test/` folder**: everything (Metadata file, Manifest, `--status`, merge) is keyed by file name inside one Pool folder; moving files out would break all of them.

## Consequences

- `fraction` and `background_ratio` are stored in the Metadata file instead of `structure --test` on every run. Changing them only affects images not decided yet; nothing already reserved moves out.
- Decisions are random and not seeded; that is fine, because they are recorded.
- Reserved images can still have their Boxes fixed (`--redo`, box tightening), become Incomplete through a new Label, or be Discarded; an Incomplete or Discarded image drops out of the test Split but stays reserved. A Discarded image no longer counts towards the reserve, so later images top it up. Forbidding edits would leave wrong Boxes in the very images every run is measured on.
- Because the test Split can still change that way, and grows with the Pool, every score records a fingerprint of the test Split it was measured on: a short hash of its images' names, their Boxes and the Label set, cheap enough to compute on every run. The same fingerprint means two scores are directly comparable; a different one means the old model must first be scored again on the current test Split (`joda test`, ADR 0023). Since the reserve grows as images are annotated, fingerprints usually differ between runs with annotating in between.
- `merge` carries each image's decision over under its new name, with reserved winning over not reserved, so a test image never leaks into train. It may be deprecated once Projects arrive.
- Existing Pools have no decisions yet; annotate decides all their annotated images the next time it runs.
