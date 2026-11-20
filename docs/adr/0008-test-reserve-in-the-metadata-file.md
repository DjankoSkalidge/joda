# The Test reserve is decided once per image and recorded in the Metadata file

`structure` used to shuffle all usable images on every run and divide them anew, so once the Pool had grown, the same seed gave a different test Split. A former train image could end up in test, which flatters the new model, and the old model could not be scored fairly on the new test Split, since it had trained on part of it. That made "did this change help?" unanswerable. So each image is now reserved for Test or not exactly once: the first time it is usable for a Training set (annotated, not Incomplete, not Lost). The decision is recorded either way in the Pool's Metadata file and never changes. The test Split of every Training set is exactly the Test reserve; train and val are reshuffled each run from the images that are not reserved.

## Considered Options

- **Record only the reserved images**: smaller, but an image decided "not reserved" looks the same as one never decided, so every run would roll the dice again for the train images and the reserve would creep upward.
- **Decide from a hash of the file name**: no stored state, but `merge` renumbers every image (ADR 0005), which would reshuffle the reserve.
- **Record it in the Manifest**: the Manifest belongs to add-to-pool, and a Pool filled by hand has none.
- **A separate `Test/` folder**: everything (Metadata file, Manifest, `--status`, merge) is keyed by file name inside one Pool folder; moving files out would break all of them.
- **Decide in annotate, when annotating is done**: sessions usually end partway, so there is no "done" moment; deciding when a Training set is built keeps annotate a tool that only records Boxes.

## Consequences

- The reserve fraction is set once in the Metadata file (default 10%, later an argument of `init`) instead of `structure --test` on every run. Changing it only affects images not yet decided; nothing already reserved moves out.
- The Negative ratio is applied when choosing which new images to reserve, not when copying the test Split. Dropping surplus Negative samples from test at random per run would make the test Split differ between runs again.
- Reserved images can still have their Boxes fixed (`--redo`, box tightening), become Incomplete through a new Label, or be Lost; an Incomplete or Lost image drops out of the test Split but stays reserved. Forbidding edits would leave wrong Boxes in the very images every run is measured on.
- Because the test Split can still change that way, every score records a fingerprint of the test Split it was measured on (its images and their Boxes). Scores are compared only when their fingerprints match; otherwise the old model is scored again on the current test Split.
- `merge` carries each image's decision over under its new name, for as long as merge exists (it may be deprecated once Projects arrive). The merged reserve can be a little off the fraction; images decided later even that out.
- Existing Pools have no decisions yet and will be decided fresh; how they are migrated is left for later.
