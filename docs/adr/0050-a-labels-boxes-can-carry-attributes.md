# A Label's Boxes can carry Attributes

Supersedes ADR 0046 (*A Label can be split into new Labels*).

A Pool annotated for `hand` can be the start of a detector that tells left hands from right ones. ADR 0046 did that by splitting `hand` into the new Labels `left_hand` and `right_hand`. That took the hand away: a split changed the Label set for good, ran one at a time, locked annotate's old Label while it lasted, and a second question about the same hands (a baby's, a kid's or an adult's?) meant splitting again into `left_baby_hand` and five more. So a Box now keeps its Label and carries Attributes: `hand` with `orientation` left or right, and `maturity` baby, kid or adult, side by side. The Split Label tool's sorting screen stays, and sets one Attribute at a time. Training chooses, per run, whether a Label is one class or a class per Choice.

## What an Attribute is

- **An Attribute belongs to one Label** and has 2 to 6 Choices, one of which a Box may have. A Label can have several Attributes. Attributes are on Boxes only, not images.
- **Unset is a value of its own:** a Box without one has not been sorted yet. There is no built-in *unknown* Choice; add one as a Choice when it is a real answer.
- **Names** follow the Label name rules: not blank and no commas. An Attribute's name is unique within its Label, a Choice's within its Attribute.
- **Attributes stand apart from Checked Labels and Incomplete images.** An image checked for `hand` is complete whether or not its hands are sorted; the Dashboard counts the unset values on their own.

## The Metadata file

```json
"attributes": {"hand": [{"name": "orientation", "choices": ["left", "right"]},
                        {"name": "maturity", "choices": ["baby", "kid", "adult"]}]},
"annotations": {"a.jpg": {"boxes": [{"label": "hand", "cx": 0.3, ..., "attributes": {"orientation": "left"}}]}}
```

- Definitions under `attributes`, per Label, in the Label set's order. A Box keeps only its set values; a Box without any has no `attributes` key. A file without them, from before this ADR, has none. The format stays at version 1 (ADR 0043).
- The loader refuses a value of an Attribute or Choice the Label does not define.
- **A file with a Label split still in progress is refused**, with a message to finish or cancel it with the jdas version that started it: `split-label` is gone, and a half-split Label set cannot be read as Attributes.

## Changing Attributes

`jdas attribute add|rename|add-choice|rename-choice|remove-choice|delete POOL --label hand --name orientation ...`, and the same from the Dashboard (`POST /api/attributes`):

- **Adding** an Attribute or a Choice changes no Box. **Renaming** one renames the values on every Box with it.
- **Removing a Choice** unsets it on its Boxes, and **deleting an Attribute** takes its values off every Box. Both ask first, with the number of Boxes that lose their value (`-y` answers yes).
- An Attribute keeps at least 2 Choices and at most 6.
- Each change is a line in the Project log (`event: "attribute"`), with the Boxes it changed.

## Sort Boxes

**`jdas sort-boxes POOL --label hand --attribute orientation [--remote]`** sets one Attribute, a Box at a time, on the screen ADR 0046 built: the Box on its whole image and in a crop, a button and key (1 to 6) per Choice, and Back, Skip and Delete Box.

- **The queue** is the Label's Boxes with that Attribute unset, in annotate's image order, Test reserve included: the Boxes stay Ground Truth. It is refused when there are none.
- **Each decision is saved at once.** Quitting halfway loses nothing, and the next session starts with the Boxes still unset. Nothing records a session in progress: the unset Boxes are the progress.
- **The screen also shows the Box's other values**, read-only, such as `maturity: adult` while sorting by orientation.
- **Three homes**, as before (ADR 0047): a Tk window from the terminal, a view over the Dashboard holding the Pool's lock while open, and a page on a phone or tablet with `--remote`.
- **The Project log** gets a `sort-boxes` line per session that sorted or deleted a Box.

## Annotate

- **Moving or resizing a Box keeps its values; giving it another Label drops them.** A new Box starts unset.
- Annotate shows a selected Box's values, read-only. Setting them while drawing is left for later.

## Training by an Attribute

- **`jdas train ... --classes hand:orientation`** trains `hand` by its orientation: each Choice is a class of its own, named `label_choice` (`hand_left`, `hand_right`), in the Label's place in the class order. Other Labels stay one class each. One Attribute per Label per run; several Labels may each have one (`--classes hand:orientation,dog:pose`).
- **Refused while any Box of that Label has it unset**, in train, val or test: such a Box would have no class. The message points at `sort-boxes`. A class name that would be a Label in the Label set is refused, as are two classes with the same name.
- **The run records its classes** under `classes` in `jdas_train.json`: each class's name, Label, Attribute and Choice. A plain run records `null`, and is read as each Label its own class, as every run before this ADR.
- **`jdas test`, inspect and Suggestions read the Pool's Boxes as the run's classes, with the values as they are now.** The test fingerprint is taken on the class names, so a re-sorted Box in the Test reserve makes a new test.
- **`--suggest-from` such a run** suggests plain `hand` Boxes, unset: the Choice of the class is not set. Annotate does not show a Suggestion's values, so a guessed value would be saved without anybody seeing it, and once set it would never come back to Sort Boxes. Where two classes of one Label overlap on one object (`hand_left` and `hand_right` on one hand, IoU 0.5 or more), the more confident one gives the Suggestion.
- **Each class gets its own scores and its own Confidence threshold** (ADR 0033): Compare and inspect show `hand_left` and `hand_right` as they show Labels.
- **A run whose classes the Pool no longer has**, after a Choice or Attribute was renamed or removed, keeps its scores and can be inspected; `jdas test` refuses it. Its Suggestions need only the Label, so they still work.
- **The Train dialog** has a dropdown per Label with Attributes: *as hand*, or *by orientation*.

## The Dashboard

- **Add Attribute** in the Annotations panel, where Split Label was: a Label, a name and 2 to 6 Choices, and *Add and start sorting* (or *Add* alone). Under each Label a bar per Attribute shows how many Boxes have each Choice and how many are unset; clicking it opens the Attribute to edit it.
- **Sort Boxes** loops on the Annotations hexagon while any Box has a value unset, with its Nudge (*N values left to set*). Its dialog lists each Label and Attribute with Boxes unset, to pick one to sort.

## Considered Options

- **Keep Label split, and add Attributes beside it:** two ways to say the same thing, and a split's restrictions for nothing.
- **Cross-product classes (`hand_left_adult`)** when training by several Attributes at once: left for later. One Attribute per Label per run keeps the class count small and the scores readable.
- **A built-in *unknown* Choice:** some Attributes have no unknown (a cat is big or small); a Choice the user adds says it where it is meant.
- **Attributes on images too** (*night*, *indoor*): left for later.
- **Freezing a run's classes to the values it trained on** (a copy of the Pool's values in the run): `jdas test` already uses the Pool as it is now for Boxes; values are no different.
- **Suggestions with the class's Choice set:** what the first version did. It saved the model's guess as if a person had sorted the Box, out of sight, and kept it out of Sort Boxes for good. Showing values in annotate, and a way to clear them there, would make it safe; until then, Suggestions leave values unset.
- **Sorting several Attributes on one screen:** one question at a time is faster to answer, and keys 1 to 6 stay one Choice each.

## Consequences

- A Box is no longer just a Label and a place: anything that rebuilds Boxes (annotate's page, Suggestions) carries their values through, or drops them on purpose.
- The Label set no longer shrinks: ADR 0046's one exception is gone.
- A run's classes may differ from the Label set's names; whatever reads a run's Labels reads its classes instead.
- Project logs with `split-label` lines still read, but the Dashboard no longer shows those lines.
- Left for later: setting values in annotate, a Review mode to check values already set, filtering by an Attribute in training and analysis, image-level Attributes, cross-product classes, and importing Attributes from COCO or CVAT.
