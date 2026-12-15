# A Class map names each class by its Label and values

Builds on ADR 0050 (*A Label's Boxes can carry Attributes*), and does what it left for later as cross-product classes.

`--classes hand:orientation` trains a Label by one Attribute: a class per Choice, named `label_choice`. A detector for left and right adult hands, with every child's hand in one class, cannot be asked for that way: it needs a class per combination of values, only some of them, and names of its own. Nor can a class take several Choices of one Attribute: `truck` and `sportscar` from a car's `type` of truck, ferrari or lamborghini. So a run can instead be given a **Class map**: a JSON file that names each class, and says which Label's Boxes, with which values, it holds.

## The Class map

```json
{
  "hand_left_adult":  {"label": "hand", "values": {"orientation": "left", "maturity": "adult"}},
  "hand_right_adult": {"label": "hand", "values": {"orientation": "right", "maturity": "adult"}},
  "hand_young":       {"label": "hand", "values": {"maturity": ["baby", "kid"]}},
  "dog":              {"label": "dog"}
}
```

- **Each key is a class, in class-ID order.** Its value names one **Label**, and the **values** a Box of that Label must have: per Attribute, a Choice, or a list of Choices the Box must have one of. Without `values`, or with `{}`, the class holds every Box of the Label: the Label trained plainly, under any name.
- **One Label per class.** A class that holds Boxes of several Labels (`vehicle` for `car` and `truck`) is not possible: a Suggestion from it could not say which Label to suggest.
- **Only the Labels the map names are trained on.** Boxes of the others are left out and images need only be checked for the named Labels, as with `--only-labels` (ADR 0017).
- **The map is the contract**: it is what the run records, and what any way of entering it (a dialog on the Dashboard, later) produces.

## What is refused

Before anything is written, when the map is read:

- Not a JSON object of objects; an unknown key in a class; a class named twice; a class name that is blank or has a comma.
- A Label not in the Label set; an Attribute the Label does not have; a Choice the Attribute does not have; an empty list of Choices, or one naming a Choice twice.
- A class with the name of a Label in the Label set, unless it is that Label's own class.
- **Two classes of one Label that could both hold a Box**: no Attribute where they ask for Choices with none in common (`{"orientation": "left"}` and `{"maturity": "adult"}` both hold a left adult hand, as do `{"maturity": ["baby", "kid"]}` and `{"maturity": ["kid", "adult"]}`). Each Box is in one class at most.

And when the Training set is planned, and again by `joda test`, on the images it uses:

- **A Box of a named Label that is in no class.** It is not left out: the model would learn that object as background. When a class asks for an Attribute the Box has unset, the message points at `sort-boxes` for it; otherwise it names the values no class holds (`hand with orientation=left, maturity=baby`), to add a class or change one. This is ADR 0050's rule for unset values, made general.

## Running with it

- **`joda train ... --classes-file MAP.json`**, or `--class-map JSON` with the map itself, for a Pool only. It cannot be given with `--classes` or `--only-labels`: the map says both.
- **`--classes hand:orientation` stays**, as shorthand for the map it stands for: a class per Choice, named `label_choice`, the other Labels plain.
- **The run records its classes** under `classes` in `joda_train.json`, in class-ID order: `{"name", "label", "values"}` each, `values` as the map gives them (a lone Choice as a string, several as a list) and left out when empty. A record from ADR 0050, with `attribute` and `choice`, is read as one value. A run of plain Labels under their own names records `null`, as before.
- **The Dashboard's Train dialog** builds a map with *custom classes…* in a Label's dropdown, beside *as hand* and *by orientation*: a row per class, a name and the Choices it takes per Attribute (ticked in a list; none ticked is *any*), starting from the Attribute chosen before. It sends the whole map as `class_map` (other Labels as themselves or by their Attribute), not `only_labels` or `by_attribute`. `POST /api/class-map/preview` gives each class's Boxes and the Boxes in no class, by their values; the dialog lists those with a button that adds a class for them, and waits to start until there are none. The map goes to the run as `--class-map JSON`, so the run's recorded command can be run again, and no file is left outside the run's folder.
- **`joda test`, inspect, Suggestions, scores and thresholds** work on the recorded classes as ADR 0050 describes; nothing about them changes. A run whose map names an Attribute or Choice since renamed or removed keeps its scores, and `joda test` refuses it.

## Considered options

- **A list of Choices per class** (`{"hand_left_adult": ["left", "adult"]}`): shorter, but two Attributes may share a Choice name, and the Label would have to be guessed.
- **Leaving out Boxes in no class**: they would be in the images unannotated, which teaches the model they are background.
- **Classes over several Labels**: Suggestions and inspect take a class to stand for one Label; left for later.
- **Checking that a Label's classes hold every combination of values when the map is read**: combinations that no Box has would have to be listed too. Refusing the Boxes that are in no class asks only for what the Pool holds.
- **Writing the JSON in a text box on the Dashboard**: the map's names are free, but its Labels, Attributes and Choices are not, and a table of dropdowns cannot get them wrong.
- **A file per run in `class_maps/` in the Project**, named by `--classes-file`: how the Dashboard first did it (amended 2026-12-15). It kept a second copy of what the run records under `classes`, away from the run, that stayed behind when the run was deleted.
- **Writing that file into the run's folder**: `joda train` makes the folder, and refuses one that exists, so the Dashboard cannot put the map there first.
- **Rows of one name merged into one class**, a row per Choice, instead of a list of Choices: the map is keyed by class name, so it could not hold the rows apart, and a class would be spread over rows.
