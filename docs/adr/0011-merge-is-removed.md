# Merge is removed: a Project holds one Pool

Deprecates ADR 0005.

`joda merge` copied two or more Pools into a new one, renumbering every image (ADR 0005). Since Projects (ADR 0010), it no longer fits. Its output was a Pool outside any Project, made from Pools that each sat in a Project of their own, so the result belonged nowhere, and the inputs' runs stayed behind. The renumbering cut the history off: every earlier Training run's `training_set/` and `joda_train.json` name images by their old names, so no run connects to the merged Pool. And it carried the most Test reserve special cases: reserved winning over not reserved, undecided images left for the next annotate, and the settings taken from the first input. So it is removed, with its tests and `write_manifest`, which only merge used.

## Considered Options

- **Keep it, making its output a Project**: still renumbers, so earlier runs lose their link to the images, and two Test reserves still have to be reconciled.
- **Deprecate it first, remove it later**: there is no other user to warn; the code stays in git.

## Consequences

- Combining annotated work from two Pools is no longer possible with joda. If that need comes back, it fits the guarded flow as an import into an existing Project, which keeps the Annotations and decisions and numbers the new images on, rather than as a new Pool.
- Pools made by merge before now still work with every command; `joda init` on the folder around one adopts it, and annotate decides any images it left undecided.
