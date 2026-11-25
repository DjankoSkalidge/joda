# One command changes a Pool at a time

`annotate` loads the whole Metadata file when it starts and rewrites all of it from memory on every save. Two annotate sessions on one Pool therefore overwrite each other's Annotations, Discarded images and Test reserve decisions, without any error; two `add-to-pool` runs both continue the numbering from the same image and overwrite each other's pictures and Manifest lines. This was already possible from two terminals; a Dashboard button that opens annotate makes it a double click away. So the commands that change a Pool, `init`, `annotate` and `add-to-pool`, each hold an exclusive `flock` on `jdas_pool.lock` in the Pool for as long as they run, and refuse to start while another holds it, saying which command has the Pool open and since when. The file holds the pid, the start time and the command line, and is deleted when the command ends.

This is a separate decision from ADR 0013: it protects the Pool whether or not a Dashboard exists, while ADR 0013 lets the Dashboard follow a Training run. They share the same locking helper and the same limits.

`inspect` and `train` only read the Pool and take no lock. Every write of the Metadata file is atomic, so a reader sees either the old file or the new one; you can keep annotating while a model trains.

## Considered Options

- **A lock per file** (the Metadata file for annotate, the Manifest for add-to-pool): adding pictures while annotating would be allowed, but there would be two locks to explain for a workflow nobody uses; annotate does not see the new pictures until it is started again anyway.
- **Merge on save** (read the Metadata file again and apply only this session's changes): no refusals, but two sessions can still decide the same image differently, and the Test reserve's tallies (ADR 0008) assume one writer.
- **Warn instead of refusing**: the overwrite happens silently later, long after the warning has scrolled away.

## Consequences

- A Pool open in annotate cannot be added to until annotate is closed.
- The same limits as ADR 0013: Linux and macOS, and a local disk.
- A `jdas_pool.lock` left behind by a crash is not locked and does not block the next command.
