# A Training run can leave out Source folders: `train --without-folders`

A Pool grows from many Source folders, and not all of them help every model: pictures from another camera, another season or a test shoot. `jdas train --without-folders /photos/2023,by-hand` trains on the Pool without the pictures picked from those folders. Like `--only-labels` (ADR 0017), it is an option of one Training run from a Pool, refused for a Training set made elsewhere, and recorded in the run (`jdas_structure.json`, `jdas_train.json`). Nothing about the Pool changes.

- **A picture's Source folder comes from the Manifest**, which already records where each picture was picked from (`<image>\t<source>`, a video frame as `<path>@<seconds>`). Its folder is the source's parent. Pictures whose source is not a path, or that have no Manifest line (added by hand, dropped on the Dashboard as `upload:<name>`, ADR 0019, or a Pool without a Manifest), together form one Source folder, named `by-hand` on the command line and "Added by hand" on the Dashboard. A real folder called `by-hand` is reached by its path.
- **Any folder, with everything under it**: `/photos/2023` leaves out `/photos/2023/may/…` too, but not `/photos/2023b`. A folder that holds no picture of the Pool is refused, as an unknown Label is.
- **A leave-out list, not a keep list**: Source folders added later, by a new add-to-pool, join the next run unless they are left out too.
- **The Test reserve stays whole**: a reserved image in a left-out folder still goes into the test Split, so the test fingerprint (ADR 0008) does not change, and the run's scores compare directly with runs on the whole Pool. Left-out folders only take pictures out of train and val. The test scores then also say how the model does on pictures like those it never trained on.
- **Annotating does not change**: pictures in left-out folders still need annotating, are Unannotated or Incomplete as before, and count for the Nudges, which look at the whole Pool.
- **The Dashboard** lists about 15 Source folders in the Pool panel, from collapsing the tree of folders: the folder with the most pictures is split into its subfolders first, as long as the list stays short. Every folder the newest run from the Pool left out is always listed on its own, switched off. The switches start from that run's choice, and the next Train request sends them; the Dashboard writes nothing. Switches changed on the page are a draft kept in the browser (`localStorage`, per Project), so a reload keeps them, until a newer run from the Pool appears: that run, finished, stopped or failed, from the Dashboard or the CLI, set the toggles, so its choice is the new start. The panel says which run the switches start from, or that they changed since it, with a Reset.
- **A folder that holds pictures itself stays one entry** when it is split, with its subfolders listed under it and counted apart. Leaving out a folder always leaves out everything under it, so there is no way to leave out only the pictures directly in it; switching it off on the Dashboard switches its subfolders off too.

## Considered Options

- **Switched-off folders saved in the Project** (`jdas_project.json`), used by every run until changed: closer to "the active part of the Pool", but something has to write it. The server writing it itself would be a second exception to ADR 0012 after deleting runs (ADR 0020), and a command for it would be a command to only flip a setting. Each run would still have to record its own copy, or an old run could not be explained. Per run, the run's record is the only place it lives, and the newest run's choice serves as the saved state.
- **The source path in the Metadata file**, per image: the Manifest already holds it, and two records of one fact can disagree.
- **A keep list** (`--only-folders`), like `--only-labels`: a new Source folder would be left out of every run until someone switched it on, so a run started from the newest run's choice would silently miss the newest pictures.
- **Leave reserved images of left-out folders out of test too**: the test Split, and with it the fingerprint, would differ per choice of folders, so no run could be compared with another without testing again.

## Consequences

- A Source folder is named by the path recorded when it was picked. Source Media that has since been moved or renamed is still named by its old path; it is only a name here, nothing is read from it.
- The Train Nudge does not know about left-out folders: annotating only in a left-out folder still brings it back.
- A run on part of the Pool reports its Background ratios and its warnings over the pictures it kept.

## Amended

The Pool panel's list of Source folders is at most 25 long, up from about 15: the tree is still split only while the list stays within that, and folders a run left out are still listed past it.
