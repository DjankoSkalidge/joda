# A Label can be split into new Labels

Superseded by ADR 0050: a Box keeps its Label and carries Attributes instead, and `split-label` is gone. Sort Boxes, its three homes and its screen stay, sorting by Attribute.

A Pool annotated for `hand` can be the start of a `left_hand` / `right_hand` detector, but nothing in joda could take a Label apart: the Label set only ever grew (`_merge_labels`), and the loader refuses a Box or a Checked Label that is not in it. Redrawing every hand would throw the Boxes away. So `joda split-label` sorts the Boxes of one Label into new ones, a Box at a time, keeping each Box's place on the image.

## How a split runs

- **`joda split-label POOL --label hand --into left_hand,right_hand`** starts one: 2 to 6 new Labels, which must be new names, not the old Label and not one in the Label set. The new Labels join the Label set right after the old one, so the class IDs of the Labels before it do not move: `[cat, hand, dog]` becomes `[cat, hand, left_hand, right_hand, dog]`, and `[cat, left_hand, right_hand, dog]` once it finishes. Only one split at a time.
- **The Metadata file** records it as `"label_split": {"old": "hand", "new": [...]}`, or `null`. A file without the key, from before this ADR, has none; the format stays at version 1 (ADR 0043).
- **Each decision relabels its Box at once** and is saved, as Save & Next is. A Box that still has the old Label is undecided, so progress is counted from the Boxes themselves and nothing else needs keeping in step with them. Quitting halfway loses nothing.
- **The queue** is every Box of the old Label, in annotate's image order, an image's Boxes one after another, Test reserve images included: the Boxes stay Ground Truth and the reserve decisions (ADR 0008) are untouched. Images no longer in the folder are in it too, so their Boxes can be deleted; otherwise they would keep the split from ever finishing.
- **The decision screen** shows the Box on its whole image, with the image's other Boxes faint, and in a crop around it with half the Box on every side (at least 12% of the image), for small Boxes. A button per new Label, numbered, with keys 1 to 6; **Back** (Backspace) undoes the last decision, **Skip** (S) leaves the Box for a later session, **Delete Box** (Delete) removes one that is not a hand at all. Discarding is annotate's.
- **It finishes on its own** when no Box of the old Label is left: the old Label leaves the Label set and every image's Checked Labels, and `label_split` goes back to null. Skipped Boxes keep it open. Back cannot undo the last decision once it has finished the split.
- **`--cancel`** turns every Box of the new Labels back into the old Label and drops the new Labels from the Label set and the Checked Labels. Boxes deleted during the split stay deleted.
- **The session has three homes**, as annotate's does: a Tk window from the terminal (`joda split-label`), a view over the Dashboard, and a page on a phone or tablet (`--remote`); see *Where a session is held* below and ADR 0047.
- **The Project log** gets a `split-label` line per session that sorted or deleted a Box, and one for starting and for cancelling, with the counts and whether it finished the split.

## Checked Labels

An image becomes checked for every new Label once it is checked for the old Label and no Box of the old Label is left on it: at once for the images with none (Background images included), at their last decision for the others. An image never checked for the old Label is not checked for the new ones either. An image that still holds a Box of the old Label is never checked for the new ones, whatever saved it; the Pool keeps this true on every write. So a split never makes a complete image Incomplete, and never vouches for one nobody looked at.

## The other commands

- **annotate** never checks the old Label while a split runs: its Boxes are locked, as other Labels' are in an `--only-labels` session (ADR 0034), the new Labels are drawn instead, and `--only-labels` with the old Label is refused. An image still holding Boxes of the old Label is the split's to finish for the new Labels: it is neither Incomplete nor in annotate's queue for them (only for a Label it is missing besides), and the Dashboard counts it as *to split*. Save & Next still checks every Label, the old one too: whoever looked for left and right hands looked for hands.
- **train** refuses the old and the new Labels while the split runs, with or without `--only-labels`; leaving them all out with `--only-labels` trains on the others. A run on `hand` would see fewer hands every session, and a run on `left_hand` would learn from images whose hands are still unsorted. **test** refuses a run on any of them for the same reason.
- **Runs trained on the old Label** are left as they are, scores and all, and can still be inspected. Once it has left the Label set, `joda test` refuses them with its message for a Label the Label set does not have, and `--suggest-from` such a run suggests nothing for the new Labels.
- A split may start while a Training run trains: a run builds its Training set, and records the test fingerprint, when it starts, and never reads the Pool again.

## The Dashboard

- **Split Label**, beside Add Label in the Annotations panel, opens a dialog: the Label to split (those with Boxes, with their counts), 2 to 6 new names checked as they are typed, and *Sort on a phone or tablet*, kept in the browser. *Start sorting* starts the split and its first session at once.
- **Sort Boxes** loops from the Annotations hexagon back into it while a split is in progress, with its Nudge (*N hand Boxes left to sort*). It opens a dialog with *Continue sorting* and *Cancel the Label split…*, which asks again and says what it does.
- On this computer Boxes are sorted over the Dashboard itself, as an Inspection is shown (ADR 0041): no tab, link or second port. On a device, the QR code shows under the hexagons with Stop, as for annotate.
- The Train dialog greys out the split's Labels, and Annotate's lists the Labels without the old one.

## Where a session is held

As for annotate and inspect (ADR 0047):

| Where you sort | Held by | Shown in |
|---|---|---|
| From the terminal | `joda split-label` | a Tk window (`label_split_ui.py`) |
| Over the Dashboard | `joda serve` itself (`dashboard/label_splitting.py`), under `/api/label-split` | the Dashboard's page (`LabelSplitOverlay`) |
| A phone or tablet | `joda split-label --remote`, a server of its own | its page (`frontend/label_split.html`), with a QR code |

- **Over the Dashboard it holds the Pool's lock while it is open**, which an Inspection never needs: sorting changes the Pool. Its holder reads *Sort Boxes in the Dashboard (joda serve)*. It closes on *Close*, when the page is left, and when `joda serve` stops; every decision is saved already, so closing loses nothing.
- **On a device, the command serves it**, as annotate --remote does, with the same token, one device at a time, and the same checks on every request, shared in `joda.device_app`.
- **One view, one set of models.** Both servers answer with `joda.label_split_web.models` (`SplitState` and the rest), so the page's types are the same, and `LabelSplitView` takes where its session is held as a small backend.

## Considered Options

- **Keep decisions in a list, by image and Box position, and apply them at the end:** Boxes have no ids, so any edit between sessions would shift the positions; and it would keep a second record of what the Boxes already say.
- **Take the old Label out of the Label set at the start:** the loader would then need an exception for Boxes and Checked Labels of a Label the Label set does not have.
- **Allow the old name among the new ones (`hand` into `hand` and `glove`):** a sorted `hand` Box would look just like an unsorted one. A rename can come later.
- **Mark the new Labels checked only when the split finishes:** every image would be Incomplete for the whole split, and annotate's queue and Nudge would offer the whole Pool.
- **Refuse annotate during a split:** a split can last days, and would block annotating new pictures all that time.
- **Swipes for the choices, spread round a circle:** left out for now; buttons and keys come first.
- **On this computer too, a `joda split-label` process with its own server, in a tab:** what the first version did, reusing the device path; see ADR 0047.
- **From the terminal, the page in this computer's browser:** what the second version did. It needed the `dashboard` extras for a command that is otherwise plain joda; a Tk window, as annotate and inspect have, does not (ADR 0047).

## Consequences

- A Pool can hold a Label set that shrinks, once: the old Label of a finished split is gone, with every Box of it given a new Label or deleted.
- Old runs on the old Label stop being comparable with new ones, which train on the new Labels; their own scores stay.
- `annotate --remote` and `split-label --remote` share one server core, so a fix to the device checks reaches both.
- `joda serve` can hold the Pool's lock itself, for as long as Sort Boxes is open over a page.
