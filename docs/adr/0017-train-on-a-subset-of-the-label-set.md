# A Training run can train on a subset of the Label set: `train --only-labels`

`jdas train --only-labels pigeon,sparrow` trains a model on those Labels only, from the same Pool. It is a Pool option, like `--val`, and refused for a Training set made elsewhere.

- **Class IDs** follow the Pool's Label order, not the order typed: the run's Labels are numbered 0, 1, … in the order they have in the Label set, so a Label's place is predictable and two runs on the same Labels number them alike.
- **Boxes of other Labels are dropped**, and an image whose only Boxes are of other Labels becomes a Background image: for a pigeon-and-sparrow detector, a crow is background. This also holds in the test Split, which is still the whole Test reserve, so its share of Background images goes up; that is accepted.
- **An image is usable when it was checked for the chosen Labels**, not for the whole Label set. An image that is Incomplete for a Label left out is used: after adding `gull`, a run on `pigeon,sparrow` still trains on every image annotated before.
- **The run records its Labels** in `jdas_structure.json` and `jdas_train.json`, and the Dashboard shows them. The test fingerprint (ADR 0008) hashes the Labels and the label files, so it differs from a run on the whole Label set: scores only compare between runs on the same Labels, as they should.

## Considered Options

- **`train --labels`**: shorter, but `annotate --labels` means "the whole Label set, with new Labels at the end"; one name with two meanings would be misread.
- **Leave out images whose only Boxes are of other Labels**: the test Split's share of Background images would stay as reserved, but the test Split would shrink and differ per subset, and the model would never see the other objects as background, which it will meet in use.
- **Class IDs in the order typed**: lets someone choose the order, but nothing needs a chosen order, and two runs on the same Labels could number them differently.

## Consequences

- "Incomplete" now depends on what a run trains on; annotate still calls an image Incomplete until it is checked for the whole Label set.
- A run on a subset reports Background ratios over its own Labels, and warns about a Test reserve with too few Background images as before; it does not warn about too many.
