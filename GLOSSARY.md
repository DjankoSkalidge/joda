# jDAS

Data annotation and structuring: turning a folder of images into a structured object-detection dataset.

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
The ordered list of Labels belonging to a dataset. The order determines the class IDs at export.
_Avoid_: Classes, label map

**Negative sample**:
An image whose Annotation contains zero Boxes — deliberately confirmed to contain no objects of interest.
_Avoid_: Background image, empty image, unannotated image

### Image status

**Unannotated image**:
An image in the folder that has neither an Annotation nor been Lost.
_Avoid_: Skipped image, negative sample

**Skip**:
Deferring an image without recording anything; it remains an Unannotated image.
_Avoid_: Lose, ignore

**Lose**:
Deciding an image must never be part of the dataset (e.g. blurry or irrelevant), making it a Lost image.
_Avoid_: Exclude, Skip, reject, delete

**Lost image**:
An image that has been Lost. It has no Annotation and does not count as unannotated.
_Avoid_: Excluded image, skipped image, rejected, deleted

### Storage

**Dataset folder**:
The folder of source images being annotated, holding the Metadata file.
_Avoid_: Dataset (on its own), input folder, image folder

**Metadata file**:
The `jdas_metadata.json` file in a Dataset folder's root; the single source of truth for the Label set, every Annotation, and every Lost image.
_Avoid_: Labels file, annotation file

**Manifest**:
The `manifest.txt` written by `dataset-picker` in a Dataset folder, recording the source (a photo, or a video and moment) of each image.
_Avoid_: Source list, index

### Structuring

**Training set**:
The folder the structuring tool produces from a Dataset folder: copies of the annotated images and their labels, divided into Splits, ready for a training tool.
_Avoid_: Structured dataset, output dataset, Dataset (on its own)

**Split**:
One of the named parts of a Training set: **train** (learned from), **val** (scored during training) and the optional **test** (held back for a final check).
_Avoid_: Section, eval, partition, fold

**Source group**:
Images that are near-duplicates because they come from the same source, such as frames from one video. A Source group is never divided across Splits; an image with no shared source is a Source group of one.
_Avoid_: Cluster, video group, batch

**Negative ratio**:
The fraction of images in each Split that are Negative samples.
_Avoid_: Negative percentage, background ratio
