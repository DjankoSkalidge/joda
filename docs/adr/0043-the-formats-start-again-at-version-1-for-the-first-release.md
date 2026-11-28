# The formats start again at version 1 for the first release

Before its first public release, jdas read every older shape of what it had written: Metadata files of versions 1 to 5 (ADRs 0008, 0035, 0037, 0042), and the old keys `lost` and `excluded` for `discarded`. In the Project log it read `negative` for `background`, `lost` for `discarded`, and `date` for a reshuffle's `started`. In run records it read `ultralytics_version` for `trainer_version`, and `model` for the weights a run started from (before ADR 0018). A run record without `trainer` was taken to be Ultralytics. All of that only served Projects made by jdas before anyone else had used it, and those were converted once with a script kept outside the repo. So the code that read them is gone, and the Metadata file restarts at version 1, in the shape version 5 had:

- **Metadata file**: only version 1. `test_reserve` must be there, with `fraction`, `background_ratio` (a share or `proportional`), `reserved`, `not_reserved`, `draw`, `drawn` and `earlier_draws`. Anything else is refused as damaged, before anything is written. That includes the first version 1, which had no `test_reserve`, and versions 2 to 5, which jdas refuses as unsupported.
- **Project log**: only the current keys are read. A line with an old key gets that field empty, as with any field of the wrong kind (ADR 0016).
- **Run records**: only `trainer`, `trainer_version` and `pretrained` are read. A record without `trainer` has none, so the Dashboard shows no epochs for it.

## Consequences

- The version number stays, and so does the refusal of a version jdas does not know. The first format change after the release reads version 1 again, as ADR 0035 read version 2.
- ADRs 0008, 0035, 0037 and 0042 still describe versions 2 to 5 and the "oldest version that holds it" rule. They are history now: a Pool is always written in version 1.
- An older Project has to be converted before this jdas opens it.

## Considered options

- **Keep reading every older shape**: no one else's files need it, and each format would carry the reader for good.
- **Keep the version at 5**: nothing to convert in the version field, but the first public format would start at a number that means nothing to its users.
