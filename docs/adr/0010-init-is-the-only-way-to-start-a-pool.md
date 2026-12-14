# `joda init` is the only way to start a Pool, inside a Project

Amended by ADR 0040: init can fill the new Pool from an existing dataset (`--from`), and by ADR 0049: init can fill it with drawn pictures (`--example`).

A Pool used to start wherever `add-to-pool` first wrote images, or wherever `annotate --labels` was first run. Now `joda init PROJECT --labels …` is the only way to start one: it makes a Project folder holding `pool/` (the Pool), `runs/` (its Training runs) and `joda_project.json`. Two things have to be decided before the first image is annotated, and init is where that happens: the Label set, and the Test reserve settings (ADR 0008), which only affect images not decided yet. A single entrance also gives a Dashboard something to find: a folder holding `joda_project.json`, laid out the same way every time.

`annotate` and `add-to-pool` refuse a folder without a Metadata file and point to `joda init`; `annotate --labels` now only adds Labels to an existing Pool. `annotate`, `add-to-pool` and `train` accept a Project folder in place of its `pool/`.

## Considered Options

- **Keep `annotate --labels` as a second way to start a Pool**: flexible, but a Pool started that way never gets to choose its Test reserve settings, and there would be two entrances to keep alike.
- **init moves an existing Pool into a new Project**: convenient, but joda would be moving data, and the runs next to the old Pool would stay behind. Instead init *adopts in place*: run on a folder that already holds `pool/`, it only adds `joda_project.json` and a missing `runs/`, and changes nothing else.
- **Store more in `joda_project.json`** (the Label set, counts, the latest run): every fact already lives in the Pool's Metadata file or in the runs' records, and a second copy goes stale the moment a command runs in a terminal. It holds only a version and the date it was made (and, since ADR 0039, the Project's name, which lives nowhere else).

## Consequences

- Projects are required to start a Pool, not to use one: Pools from before Projects, and merge's output, keep working with every command, without a warning.
- `merge` is the one command that still makes a Pool outside a Project; it is to be removed.
- The Test reserve settings can only be chosen by init, and only while no image of the Pool is decided.
- A Dashboard makes Projects by running `joda init`, never by writing these files itself.
