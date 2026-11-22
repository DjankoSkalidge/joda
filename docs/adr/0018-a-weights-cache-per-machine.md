# Pretrained weights live in one Weights cache per machine, shared by every Project

Partly supersedes ADR 0007: Ultralytics no longer runs with the runs folder as its working folder.

`jdas train --model yolo26m` used to hand the bare name to Ultralytics, which downloaded the weights into its working folder, the Project's `runs/`. Every new Project downloaded the same file again (tens of MB, more for RT-DETR), and a Project could not train offline before its first run had fetched it. Now jdas looks a bare model name up in the **Weights cache**, `~/.cache/jdas/weights/` (`$XDG_CACHE_HOME/jdas/weights` when that is set, `$JDAS_CACHE/weights` to put it anywhere). A name that is not there yet is downloaded once, through the same uvx Ultralytics environment that trains (ADR 0007), and every later run in any Project trains from that file. A `.pt` file given to `--model` is used where it is, as before.

- **Ultralytics still does the download**: a short snippet calls its `attempt_download_asset` with a temporary folder inside the cache as its working folder. jdas never copies Ultralytics' release URLs, so new model names work as soon as Ultralytics knows them.
- **The cache never holds a half-downloaded file**: the download lands in that temporary folder and is renamed into place only once it is whole. A stopped or failed download leaves nothing behind, and two runs downloading the same name at once both rename a whole file, so no lock is needed.
- **The download is part of the run**: it happens after the run has taken its lock, so its output goes to the run's log and the Dashboard shows a run that is downloading as running. A failed download fails the run with "could not download …" in its record.
- **Each run records what it started from**: `jdas_train.json` keeps `model` as asked for (`yolo26m.pt`, or a file) and adds `pretrained`, the file it trained from, and `pretrained_sha256`. Ultralytics has re-released weights under an unchanged name, and the cache is outside the Project, so the hash is what still says which weights a run began with.
- **Training runs from `.ultralytics/` inside the cache**: every path Ultralytics is given is absolute, so its working folder only decides where it puts what it downloads by itself, such as the small model its AMP check loads on a GPU. That is now kept once per machine, not in `runs/`. It is not the cache itself, because jdas does not control how Ultralytics writes those files: one stopped halfway must never pass for a cached model.

## Considered Options

- **Keep the weights in each Project**: self-contained, but the same download in every Project, for files that never change per Project.
- **Ultralytics' own `weights_dir` setting**: as far as we know, Ultralytics only looks there for files it already has and still downloads into its working folder (not checked against its current source); and it is a setting of the user's own Ultralytics, which jdas should not change. When it does find a file there, jdas copies it into the cache and leaves the original alone.
- **jdas downloads from the release URLs itself**: no uvx step for a download, but jdas would have to follow Ultralytics' naming of releases and assets.
- **A lock around the download**: stops a second run from downloading the same file at the same time, but the rename already keeps the cache whole, and two runs starting at once in different Projects is rare.

## Consequences

- A Project no longer holds the pretrained weights its runs started from; the record's path and hash say which they were. A run's own weights (`best.pt`, `last.pt`) stay in its folder.
- Weights already downloaded into a Project's `runs/` are no longer used; they can be deleted, or moved into the cache.
- Deleting the cache only costs downloading again.
- The first run of a model name still needs the network, and so does uvx while it resolves `ultralytics@latest` (ADR 0007); later runs of that name download no weights.
- Whether Ultralytics puts anything else in its working folder during training has not been seen on a GPU run yet; if it does, it lands in `.ultralytics/`, not in the Project.
