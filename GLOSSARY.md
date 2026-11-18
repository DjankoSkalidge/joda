# jDAS

Data annotation and structuring: from your own photos and videos to a Training set for an object-detection model.

## Language

### Annotating

**Box**:
A single rectangle on an image together with the one Label it is tagged with.
_Avoid_: Annotation (for a single box), bbox, detection

**Annotation**:
The complete record for one image: a list of zero or more Boxes. An image either has an Annotation or it does not.
_Avoid_: Labels (for the per-image record), tags

**Label**:
A named object class that a Box can be tagged with, e.g. `cat`.
_Avoid_: Class, category, tag

**Label set**:
The ordered list of Labels belonging to a Pool. The order determines the class IDs at export.
_Avoid_: Classes, label map

**Negative sample**:
An image whose Annotation contains zero Boxes — deliberately confirmed to contain no objects of interest.
_Avoid_: Background image, empty image, unannotated image

**Checked Labels**:
The Labels an Annotation was checked for. A Label outside them means nobody has looked for it in that image yet, not that it is absent.
_Avoid_: Done labels, reviewed labels

### Image status

**Unannotated image**:
An image in the Pool that has neither an Annotation nor been Lost.
_Avoid_: Skipped image, negative sample

**Incomplete image**:
An annotated image whose Checked Labels do not cover the whole Label set, typically because a Label was added after it was annotated.
_Avoid_: Partially annotated, outdated, stale

**Skip**:
Deferring an image without recording anything; it remains an Unannotated image.
_Avoid_: Lose, ignore

**Lose**:
Deciding an image must never be part of a Training set (e.g. blurry or irrelevant), making it a Lost image.
_Avoid_: Exclude, Skip, reject, delete

**Lost image**:
An image that has been Lost. It has no Annotation and does not count as unannotated.
_Avoid_: Excluded image, skipped image, rejected, deleted

### Gathering

**Source Media**:
The photos and videos in the folder tree that pictures are picked from to add to a Pool.
_Avoid_: Library, input, originals

**Share Type**:
How a pick's count is divided among the folders that directly hold Source Media: `equal`, `square` (square root of a folder's size) or `random` (all Source Media together, no division).
_Avoid_: Weighting, distribution

**Pool**:
A big folder of images to annotate, filled by picking from Source Media or by hand. It holds the Metadata file and usually a Manifest, and is structured into a Training set once annotated.
_Avoid_: Dataset, Dataset folder, input folder, image folder

### Storage

**Metadata file**:
The `jdas_metadata.json` file in a Pool's root; the single source of truth for the Label set, every Annotation, and every Lost image.
_Avoid_: Labels file, annotation file

**Manifest**:
The `manifest.txt` in a Pool, recording the source (a photo, or a video and moment) of each picked image, so a Pool can be added to without picking a source twice.
_Avoid_: Source list, index

### Structuring

**Training set**:
The folder the structuring tool produces from a Pool: copies of the annotated images and their labels, divided into Splits, ready for a training tool.
_Avoid_: Dataset, structured dataset, output dataset

**Split**:
One of the named parts of a Training set: **train** (learned from), **val** (scored during training) and the optional **test** (held back for a final check).
_Avoid_: Section, eval, partition, fold

**Source group**:
Images that are near-duplicates because they come from the same source, such as frames from one video. A Source group is never divided across Splits; an image with no shared source is a Source group of one.
_Avoid_: Cluster, video group, batch

**Negative ratio**:
The fraction of images in each Split that are Negative samples.
_Avoid_: Negative percentage, background ratio
