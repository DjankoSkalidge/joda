# init can start a Project from a drawn Example

Amends ADR 0010, as ADR 0040 did: `joda init` stays the only way to start a Pool, and can now fill it with drawn pictures.

Trying joda means having a Pool to annotate, train on and inspect. A new user has photos but no Annotations yet, and a test or a demo needs a Project that annotate, train and inspect can all work on. So `joda init PROJECT --example pizza_hotdog` makes a Project whose Pool holds pictures drawn by joda itself: pizzas and hotdogs on a table, seen from above. Most of them are annotated with their exact Ground Truth, and the rest are left Unannotated, so the whole cycle can be tried at once: train on what is there, annotate the rest, train again.

- **Drawn, not downloaded**: no network, no licence to check, any number of pictures, and Ground Truth that is exact by construction. Each object is drawn on a layer of its own, turned and pasted, and its Box is read from the layer's opaque pixels where it lands (`joda/examples/drawing.py`), so a Box is tight at any angle. Objects never cover more than a quarter of one another (intersection over the smaller Box, as tiles are merged, ADR 0029): a mostly hidden object is a Box no annotator would draw.
- **Counts**: `--images N` pictures (default 300), `--annotated N` of them annotated (default 80%: 240 of 300), the rest Unannotated. Which ones are annotated is drawn at random, so the Unannotated ones are spread through the Pool, as in a Pool being annotated. About a tenth of the pictures hold neither Label (only a plate or a napkin), so annotated ones among them are Background images, as in real Pools.
- **The Test reserve** is drawn for the annotated pictures as for a dataset without a test Split (ADR 0040), with the usual `--reserve` and `--reserve-backgrounds`.
- **Reproducible**: `--seed N` draws the same pictures, the same annotated ones and the same Test reserve. The seed is recorded in the Project log's `init` line, with `example`, in place of `source` and `format`.
- **No Manifest**: the pictures have no source on disk, so a later `add-to-pool` has nothing to avoid; on the Dashboard they count as "Added by hand" (ADR 0028).
- **Options that do not fit are refused**: `--labels` (an Example has its own Label set), `--from` and its options; `--images`, `--annotated` and `--seed` only go with `--example`.

## An Example is a small interface

An Example is anything with a `name`, a Label set (`labels`), a one-line `description` and `draw(rng) -> Drawing`: one RGB picture and its Boxes, drawn with that `random.Random` alone (`joda/examples/base.py`). `joda.project.init_example` decides the counts, which pictures are annotated and the Test reserve, and writes the Pool; an Example only draws. Examples are listed in `joda.examples.EXAMPLES`, which `--example`'s choices and help come from. A new one, such as ping pong paddles, is one module using the helpers in `drawing.py` (a table to lay things on, `canvas`/`finish` for a turned layer, `place` and `box`) and one line in `EXAMPLES`.

## Considered Options

- **Ship a small real dataset**: real photos train a more useful model, but the wheel would carry its size and its licence, and its Ground Truth would be only as good as whoever drew it.
- **Download one on demand**: needs a network and a host that stays up, and the same licence question.
- **Write a YOLO dataset to a temporary folder and run `init --from` on it**: reuses the import, but needs label files for Unannotated pictures to be left out on purpose and copies every picture twice. Writing the Pool directly is shorter.
