# init can start a Project from an existing dataset

Amends ADR 0010: `jdas init` stays the only way to start a Pool, and can now fill it from a dataset annotated elsewhere.

`jdas init PROJECT --from FOLDER` makes a new Project whose Pool holds FOLDER's images and their Boxes, so a dataset made with another tool, or downloaded, can be inspected, annotated further and trained on like any Pool. FOLDER is read, never changed. YOLO is read first; COCO follows with the same rules (`--format coco`), and `--format auto` (the default) tells them apart.

## What is read

A YOLO dataset has no one layout, but the rule that pairs an image with its labels is fixed, by Ultralytics: the last `images` folder in the image's path becomes `labels`, and its extension becomes `.txt`; an image with no `images` folder in its path has its `.txt` beside it. So jdas does not follow `data.yaml`'s paths. It reads every image under FOLDER, and finds each one's label file by that rule. That covers the layouts in use: `images/<split>/` and `labels/<split>/` (Ultralytics, and jdas itself), `<split>/images/` and `<split>/labels/` (Roboflow), and labels beside their images (Darknet).

- **Labels**: the `names` of a `data.yaml` in FOLDER, else `classes.txt` or `obj.names` (one name per line, in class-ID order). With none of them, `--labels` names the class IDs, in order. When the dataset names its classes, `--labels` picks some of them, in the order that fixes jdas's class IDs; Boxes of the others are left out.
- **Split**: the folder names `train`, `val` (`valid`, `validation`) and `test` in an image's path, nearest the image first.
- **An image with a label file** is annotated, and checked for every Label: its Boxes, or a Negative sample when the file is empty.
- **An image without a label file** is Unannotated. In a dataset still being made, a missing file means nobody has looked at the image yet; Ultralytics' reading of it as a Negative sample would teach a model that its objects are not there.
- **A label line** is `class cx cy w h`, normalised to the image. A line with more numbers, an even number of them, is a polygon (`class x1 y1 x2 y2 ...`, segmentation): it becomes the Box around its points, since jdas has only Boxes. Any other line, or a class number with no name, stops the import and names the file and line. A Box reaching past the image is cut to it, and one with no area left is dropped, with a warning.

## How it is written

- **The images are copied** into `pool/` as `0001.jpg`, `0002.png`, and so on, in the dataset's own format, so a Pool never holds two images of the same name from different folders and nothing is lost to a new JPEG. With `--hardlink` they are hard links instead, which take no extra space; where a link cannot be made (another filesystem), the image is copied. A Pool image is only ever rewritten by replacing the file, never in place, so the dataset's own files stay as they are even when linked.
- **Upright**: an image with an EXIF rotation tag is made upright as it is imported, as annotate does on saving (ADR 0003). YOLO's numbers are measured on the upright image (Ultralytics reads it upright), so its Boxes stay as they are. A rotated image no longer shares its file with the dataset.
- **The Manifest** gets a block for the import and one line per image with its source path, so `add-to-pool` never picks one of these images again from the dataset's folder.
- **The Project log** records an `init` event: where from, the format, and how many images were imported, annotated, Negative and Unannotated.

## The Test reserve

A dataset's `test` Split is what its scores have been measured on, so it becomes the Test reserve: its annotated images are reserved, and the dataset's other annotated images are not. The reserve's share (`--reserve`) is then the test Split's own share of the images with Boxes, so the images annotated later keep it, unless `--reserve` is given. `--draw-reserve` draws a new Test reserve instead, as for annotated images in an adopted Pool (ADR 0008). A dataset without a `test` Split always gets a drawn one; its `val` Split is not used for it, since val is what training chose its best epoch on.

## Considered Options

- **Follow `data.yaml`'s `train`, `val` and `test` paths**: exact for Ultralytics' own datasets, but those paths are often absolute, on another machine, lists, or `.txt` files of image paths, and Roboflow and Darknet datasets have no `data.yaml` at all. The pairing rule is the same everywhere, so reading every image under FOLDER finds them all.
- **No label file as a Negative sample**, as Ultralytics trains on it: right for a finished dataset, wrong for one in progress, and wrong silently. An Unannotated image costs one look in annotate.
- **Refuse polygons**: they are common in Roboflow exports, and their Box is exactly the one a person would draw around the object. Keeping the polygons themselves is for when jdas has more than Boxes.
- **Re-encode every image as JPEG**, as add-to-pool does: one format in every Pool, but a lossless PNG dataset would lose detail, and a hard link would be impossible.

## Consequences

- A Pool can hold images in every format jdas reads (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), not only add-to-pool's `.jpg`. Images in other formats in the dataset are left out, with a warning.
- `init --from` needs a new or empty PROJECT; it never adopts a Pool.
- An import that stops part way leaves a `pool/` without a Metadata file and no `jdas_project.json`; delete PROJECT and run it again.
