# Annotate can check an image for some Labels only

Each annotated image records the Labels it was checked for, and an image not checked for every Label in the Label set is Incomplete (ADR 0017). `train --only-labels` already uses this: an image only needs to be checked for the Labels a run trains on. But annotate's Save & Next always checked an image for every Label, so a session could not go through the Pool for one Label, say a new one, or one that was annotated carelessly, without vouching for all the others too.

- **`jdas annotate POOL --only-labels dog`** is a session that checks only these Labels. Save & Next adds them to the image's Checked Labels and leaves the others as they were, so the image stays Incomplete until every Label is checked. Without `--only-labels` annotate checks every Label, as before. The name matches `train --only-labels`: annotate for dog, then train on dog.
- **The queue** is every image not yet checked for at least one of these Labels, Unannotated ones included, in annotate's usual order. `--redo IMAGE` re-opens exactly those images, checking them for these Labels. `--only-labels` names Labels of the Label set, also ones `--labels` adds in the same command, so a new Label can be added and checked on its own.
- **Boxes of other Labels are locked**: drawn dashed in their own colour, never selected, deleted or undone, and kept as they are when the image is saved. Only the keys of the Labels being checked are shown, each at its own number and in its own colour; the others' numbers do nothing. The status line says `checking: dog`.
- **The Test reserve** is decided at an image's first save, as always (ADR 0008), by whether it has any Box then, of any Label.
- **Skip, Discard and Previous** stay whole-image actions.
- **The Project log** records the Labels a session checked (`checked_labels`, null for every Label).
- **On the Dashboard**, a ▾ button next to Annotate lists the Labels with checkboxes, all ticked to start with. With all ticked, Annotate starts an ordinary session; with some, `--only-labels` those, and the button names them on a second row (`dog`, or `2 Labels` with the names on hover), so it grows taller but never wider and the hexagons stay where they are; with none, Annotate is disabled. The choice lasts until the page is loaded again. Add Label and annotating the Marked images check every Label, as before. The Pool panel's Boxes per Label shows for each Label how many annotated images are not yet checked for it (To check).

## Considered Options

- **Decide the Test reserve only once an image is checked for every Label**: the image's Boxes would then be known in full. But `train --only-labels dog` refuses while annotated images are undecided, so every image saved in a dog session would block the run it was saved for.
- **Hide the other Labels' Boxes**: less to look at, but a dog Box could be drawn over an object already Boxed as a cat without it being seen.
- **Let the other Labels' Boxes be edited**: one could fix a cat Box while there, but the image would then carry a changed cat Box without being checked for cat.

## Consequences

- An image saved in a dog session without a dog Box is decided for the Test reserve as a Background image, though it may hold cats annotated later. So the share of Background images in the reserve can drift a little from its target; it is never redecided.
- A Pool can be annotated a Label at a time, and trained on each Label as soon as it is checked, with `train --only-labels`.
