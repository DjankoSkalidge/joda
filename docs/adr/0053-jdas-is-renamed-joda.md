# jdas is renamed joda

Before its first public release, the project is renamed from jdas to **JODA**, the J Object Detection Application. What it does had outgrown "data annotation and structuring": it now trains, scores and inspects models too. The name changes everywhere at once, while nobody else uses it yet:

- **The package, the command and the module**: `joda`, `python -m joda`, `src/joda/`, `JodaError`.
- **Every file joda writes** takes the new prefix: `joda_project.json`, `joda_metadata.json`, `joda_log.jsonl`, `joda_train.json`, `joda_model.json`, `joda_structure.json`, `joda_train_queue.json`, `joda_train.log`, and the lock files `joda_pool.lock`, `joda_train.lock` and `joda_test.lock`. A Manifest starts with `# joda-pool-manifest`.
- **The environment variables** are `JODA_CACHE`, `JODA_PORT` and `JODA_HEADERS`, and the weights cache defaults to `~/.cache/joda/weights` (ADR 0018).
- **The Dashboard's** cookies, `localStorage` keys and request headers (`X-Joda-…`) take the new name. Settings a browser kept under the old keys are not carried over.
- **The ADRs** say joda throughout, also where they describe what jdas did, so a reader meets one name. Their file names changed with them.

joda does not read the old names. The Projects made with jdas were converted once with a script kept outside the repo, as in ADR 0043: it renames the files above, rewrites the Manifest's first line, and moves the weights cache.

## Considered options

- **Keeping the `jdas_` file names**: nothing to convert, but every Project would carry a name that no longer means anything.
- **Reading both names**: a fallback in every place a file is opened, kept forever for a handful of Projects.
- **Leaving the ADRs as they were**: true to their time, but a newcomer would read about a program that does not seem to exist.
