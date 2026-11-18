# Merging renumbers every image

`jdas merge` renames every image to a fresh sequential number (`0001.jpg`, `0002.png`, …) in input order, then filename order, rather than keeping original names. Pictures from `dataset-picker` are already numbered, so clashes between inputs are the norm, and stems must be unique because Training set label files are named by stem. Sequential numbering matches dataset-picker's own scheme, so a later `dataset-picker --force` run continues after the highest number. The Manifests are merged and rewritten to the new names, so Source groups (ADR 0004) survive — including frames of one video picked into different inputs.

## Considered Options

- **Keep names, suffix only on a clash** (`0001_2.jpg`): keeps names recognisable, but mixes naming schemes and breaks dataset-picker's numbering.
- **Prefix with the input folder's name**: collides when inputs share a folder name, and grows with every merge of a merged folder.

## Consequences

- There is no record of an image's original name; the Manifest's source path is the only link back, and only for inputs that had one.
- Lost images are not copied, and their Manifest lines are dropped, so dataset-picker may pick those sources again in the merged folder.
