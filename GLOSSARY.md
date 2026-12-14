# JODA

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
The ordered list of Labels belonging to a Pool. The order determines the class IDs at export; a Label trained by an Attribute is a class per Choice, in its place (`train --classes`, ADR 0050); a Class map sets the classes and their order itself (ADR 0051).
_Avoid_: Classes, label map

**Background image**:
An image whose Annotation contains zero Boxes — deliberately confirmed to contain no objects of interest.
_Avoid_: Negative sample, empty image, unannotated image

**Attribute**:
A question a Label's Boxes answer with one of its Choices, such as `hand`'s `orientation`. A Label can have several; each Box has a value for each, or none yet (unset). Attributes are on Boxes only (ADR 0050).
_Avoid_: Tag, property, sub-label, Label split (what ADR 0046 did instead)

**Choice**:
One of an Attribute's 2 to 6 answers, such as `left` and `right`. Trained by its Attribute, each Choice is a class of its own, named `label_choice` (`hand_left`).
_Avoid_: Option, value (a Box's value is the Choice it has)

**Class map**:
A JSON file naming each class a run trains on, in class-ID order: one Label, and the values its Boxes must have (`train --classes-file`, ADR 0051). Every Box of a Label it names must be in exactly one class.
_Avoid_: Label map, class mapping

**Sort Boxes** (`joda sort-boxes`):
Setting one Attribute on a Label's unset Boxes, a Box at a time, with a key per Choice (ADR 0050).
_Avoid_: Label split, review

**Checked Labels**:
The Labels an Annotation was checked for. A Label outside them means nobody has looked for it in that image yet, not that it is absent. Save & Next checks every Label, or only the session's with `annotate --only-labels` (ADR 0034).
_Avoid_: Done labels, reviewed labels

### Image status

**Unannotated image**:
An image in the Pool that has neither an Annotation nor been Discarded.
_Avoid_: Skipped image, background image

**Incomplete image**:
An annotated image whose Checked Labels do not cover the whole Label set, because a Label was added after it was annotated, or it was saved in a session for some Labels only. An unset Attribute does not make an image Incomplete (ADR 0050).
_Avoid_: Partially annotated, outdated, stale

**Skip**:
Deferring an image without recording anything; it remains an Unannotated image.
_Avoid_: Discard, ignore

**Discard**:
Deciding an image must never be part of a Training set (e.g. blurry or irrelevant), making it a Discarded image. It stays in the Pool's folder.
_Avoid_: Lose, Exclude, Skip, reject, delete

**Discarded image**:
An image that has been Discarded. It has no Annotation and does not count as unannotated.
_Avoid_: Lost image, excluded image, skipped image, rejected, deleted

### Gathering

**Source Media**:
The photos and videos in the folder tree that pictures are picked from to add to a Pool.
_Avoid_: Library, input, originals

**Source folder**:
A folder in the Source Media tree, together with everything under it, as a part of the Pool: the pictures picked from it. Pictures with no recorded source (added by hand or dropped on the Dashboard) together form one more, "Added by hand". A Training run can leave Source folders out (ADR 0028).
_Avoid_: Active pool, inactive path, excluded folder, source group

**Share Type**:
How a pick's count is divided among the folders that directly hold Source Media: `equal`, `square` (square root of a folder's size) or `random` (all Source Media together, no division).
_Avoid_: Weighting, distribution

**Pool**:
A big folder of images to annotate, filled by picking from Source Media or by hand. It holds the Metadata file and usually a Manifest, and is structured into a Training set once annotated.
_Avoid_: Dataset, Dataset folder, input folder, image folder

### Storage

**Project**:
The folder that holds one Pool together with the Training runs made from it, and the Project's own record. The Pool stays a folder of its own inside it. It is shown by its name, set on the Dashboard, or else by its folder's name (ADR 0039).
_Avoid_: Workspace, dataset, repo

**Example** (`joda init --example`):
A kind of drawn picture a new Project can be filled with, to try joda without photos of one's own: `pizza_hotdog` draws pizzas and hotdogs on a table, `ping_pong` paddles and balls on a ping pong table, `cars_bikes` cars and bikes in a street. joda draws each picture and knows its Ground Truth exactly; most are saved as annotated, the rest left Unannotated (ADR 0049).
_Avoid_: Demo, sample dataset, synthetic data

**Metadata file**:
The `joda_metadata.json` file in a Pool's root; the single source of truth for the Label set, every Annotation, and every Discarded image.
_Avoid_: Labels file, annotation file

**Manifest**:
The `manifest.txt` in a Pool, recording the source (a photo, a video and moment, or an image of a dataset imported with `init --from`) of each image, so a Pool can be added to without picking a source twice.
_Avoid_: Source list, index

**Project log**:
The `joda_log.jsonl` in a Project's root: one line per annotate session, add-to-pool run or Reshuffle, two per Training run (when it starts and when it ends), and one per deleted run, saying when it happened and what it did. Written by those commands, and by the Dashboard when it deletes a run; read by the Dashboard. See ADR 0016 and 0038.
_Avoid_: History, activity log, audit log

### Structuring

**Training set**:
The folder a Training run trains on: the annotated images of a Pool and their labels, divided into Splits. Each Training run from a Pool gets its own; one made elsewhere can be trained on too.
_Avoid_: Dataset, structured dataset, output dataset

**Split**:
One of the named parts of a Training set: **train** (learned from), **val** (scored during training) and **test** (a copy of the Test reserve, for the final scores).
_Avoid_: Section, eval, partition, fold, Label split (gone: Boxes carry Attributes instead, ADR 0050)

**Test reserve**:
The images of a Pool that are reserved for Test: they only ever go into the test Split, so every Training run is scored on the same images. An image is reserved for Test or not when it is first annotated, and stays that way until a Reshuffle.
_Avoid_: Held out, test set, eval set, holdout

**Reshuffle** (`joda reshuffle`):
Drawing a new Test reserve from the images that are not reserved now, after the old one has been studied too closely to score fairly; the old reserve goes to train and val. It starts a new Reserve draw (ADR 0035).
_Avoid_: Redraw, reset, re-split

**Reserve draw**:
One era of a Pool's Test reserve, numbered from 1 and ended by a Reshuffle. Every Training run records the draw it was trained under; a run from an earlier draw trained on some of today's test images, so it is not scored on them again (ADR 0035).
_Avoid_: Reserve version, generation, epoch (an epoch is a pass of training)

**Test again** (`joda test`):
Scoring a Training run's model once more, on the Test reserve as it is now, so it compares with runs trained later. The run's own test, from when it was trained, is kept beside it (ADR 0023).
_Avoid_: Re-evaluate, retest (as a word in the docs)

**Training run**:
One training of a model on a Training set, with its own numbered folder holding that Training set (when trained from a Pool), the weights (`best.pt`, `last.pt`), the training curves, the test results and a record of how it was made (`joda_train.json`). It can be deleted from the Dashboard once it is not running, folder and all, leaving no trace (ADR 0020). From a Pool, it can train on a subset of the Label set (ADR 0017) and leave out Source folders (ADR 0028).
_Avoid_: Experiment, job, training (for the result)

**Model family**:
A kind of detection model that `joda train` can train, such as YOLO or RT-DETR. It decides the default model, the training tool and what a Training set must look like.
_Avoid_: Architecture, backend, framework

**Quantized model** (`joda quantize`):
A copy of a Training run's ONNX export with its numbers stored at a lower precision, such as FP16, to be smaller and faster where it runs. It belongs to its run, keeps its own Confidence thresholds, and is scored once, when it is made, against the export it came from (ADR 0048).
_Avoid_: Compressed model, optimized model, variant, export (for the copy)

**Weights cache**:
The folder (`~/.cache/joda/weights/` by default) where pretrained weights named by a bare model name, such as `yolo26m`, are downloaded once and shared by every Project on the machine. Not part of any Project; deleting it only costs downloading again. See ADR 0018.
_Avoid_: Model cache, model store, weights folder

**Background ratio**:
The fraction of images in each Split that are Background images.
_Avoid_: Negative ratio, background percentage

### Inspecting

**Prediction**:
A rectangle a trained model proposes on an image, with a Label and a confidence from 0 to 1. Always made by a model; a Box is always drawn, or kept as a Suggestion, by a person.
_Avoid_: Detection, Box (for model output), result

**Suggestion**:
A Prediction annotate starts an image with, drawn as a Box to keep or delete (`--suggest-from`). Save & Next saves the ones not deleted as Boxes, which are then Ground Truth like any other. Each Label is suggested at its own Confidence threshold, and only for Labels the image has not been checked for yet.
_Avoid_: Pre-annotation, auto-label, proposal

**Inspection**:
Going through a folder of images with a model's Predictions drawn on them, to judge the model by eye. Read-only: nothing in the folder is changed.
_Avoid_: Evaluation, review, validation

**Confidence threshold**:
The lowest confidence a Prediction needs to be shown. Changing it during an Inspection shows which Predictions a model would keep at that setting.
_Avoid_: Score cut-off, min score

**Ground Truth**:
The Boxes a person drew for an image, which a model's Predictions are judged against; one of them is a Ground Truth Box. Shown during an Inspection next to the Predictions, it comes from the folder's Metadata file, or from the YOLO label files of a Training set.
_Avoid_: Manual Boxes, labels (for Boxes)

**Tiled inspection**:
An Inspection where the model also runs on overlapping tiles of each image, the size of its input and at full resolution, and the Predictions it finds there that it did not on the whole image are added. Toggled with T; see ADR 0029.
_Avoid_: Rolling window, sliced inference, SAHI

**Mistake**:
An annotated image or Background image whose Predictions at the Confidence threshold disagree with its Ground Truth: a Ground Truth Box no Prediction matches (missed), or a Prediction that matches no Ground Truth Box (extra). Incomplete, Unannotated and Discarded images are never Mistakes. See ADR 0025.
_Avoid_: Error, failure, wrong image

**Marked image**:
An image flagged during an Inspection for later attention, such as fixing its Boxes or adding similar pictures. The marked images are listed when the Inspection ends.
_Avoid_: Flagged, starred, selected

### Overseeing (proposed, not built yet)

**Dashboard**:
A page in the browser, served by `joda serve` on the local machine, that shows the state of a Project (Pool counts, Training runs and their scores, training progress) and has buttons that start the joda commands. It only reads the Project's files and starts commands; annotating happens in the annotate window or on another device. Inspections it holds itself and shows in its own page, since they change nothing. See ADR 0012, 0015, 0036 and 0041.
_Avoid_: GUI (for the Dashboard alone), web app, control panel, portal

**Train queue**:
Training runs set up on the Dashboard to start one after the other, each when no other run trains or is tested, while `joda serve` runs. A queued run has its name already and trains on the Pool as it is when it starts; one refused then stays queued with the reason and is passed over. Kept in `joda_train_queue.json` in the Project; paused when `joda serve` starts or a run is stopped (ADR 0052).
_Avoid_: Batch, schedule, job queue

**Nudge**:
The Dashboard's invitation to take a step now, shown under that step's button. **Add to Pool**: fewer than 100 images are left to annotate (Unannotated and Incomplete images), also in an empty Pool. **Annotate**: any Unannotated or Incomplete image is left. **Sort Boxes**: some Box has an Attribute unset. **Train**: Annotations were saved after the newest Training run with a model began, or, before there is any model, every Label is in at least 50, 100 or 150 annotated images; it goes away once a new Training run starts. Each goes away when its reason does, and several can show at once.
_Avoid_: Alert, notification, reminder, stale-model warning
