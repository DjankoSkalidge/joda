# Merging renumbers every image

Deprecated by ADR 0011: merge has been removed.

`joda merge` renames every image to a fresh sequential number (`0001.jpg`, `0002.png`, …) in input order, then filename order, rather than keeping original names. Pictures from `add-to-pool` are already numbered, so clashes between inputs are the norm, and stems must be unique because Training set label files are named by stem. Sequential numbering matches add-to-pool's own scheme, so a later `add-to-pool` run continues after the highest number. The Manifests are merged and rewritten to the new names, so a later `add-to-pool` still never picks a source twice.

## Considered Options

- **Keep names, suffix only on a clash** (`0001_2.jpg`): keeps names recognisable, but mixes naming schemes and breaks add-to-pool's numbering.
- **Prefix with the input folder's name**: collides when inputs share a folder name, and grows with every merge of a merged folder.

## Consequences

- There is no record of an image's original name; the Manifest's source path is the only link back, and only for inputs that had one.
- Discarded images are not copied, and their Manifest lines are dropped, so add-to-pool may pick those sources again in the merged folder.
