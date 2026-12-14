# init can start a Project from an existing dataset

Amends ADR 0010: `joda init` stays the only way to start a Pool, and can now fill it from a dataset annotated elsewhere.

`joda init PROJECT --from FOLDER` makes a new Project whose Pool holds FOLDER's images and their Boxes, so a dataset made with another tool, or downloaded, can be inspected, annotated further and trained on like any Pool. FOLDER is read, never changed. It can be a YOLO or a COCO dataset; `--format auto` (the default) tells them apart: YOLO by a `data.yaml`, `classes.txt`, `obj.names` or `labels/` folder, COCO by a `.json` with `images` and `categories`.

## What is read: YOLO

A YOLO dataset has no one layout, but the rule that pairs an image with its labels is fixed, by Ultralytics: the last `images` folder in the image's path becomes `labels`, and its extension becomes `.txt`; an image with no `images` folder in its path has its `.txt` beside it. So joda does not follow `data.yaml`'s paths. It reads every image under FOLDER, and finds each one's label file by that rule. That covers the layouts in use: `images/<split>/` and `labels/<split>/` (Ultralytics, and joda itself), `<split>/images/` and `<split>/labels/` (Roboflow), and labels beside their images (Darknet).

- **Labels**: the `names` of a `data.yaml` in FOLDER, else `classes.txt` or `obj.names` (one name per line, in class-ID order). With none of them, `--labels` names the class IDs, in order. When the dataset names its classes, `--labels` picks some of them, in the order that fixes joda's class IDs; Boxes of the others are left out.
- **Split**: the folder names `train`, `val` (`valid`, `validation`) and `test` in an image's path, nearest the image first.
- **An image with a label file** is annotated, and checked for every Label: its Boxes, or a Background image when the file is empty.
- **An image without a label file** is Unannotated. In a dataset still being made, a missing file means nobody has looked at the image yet; Ultralytics' reading of it as a Background image would teach a model that its objects are not there.
- **A label line** is `class cx cy w h`, normalised to the image. A line with more numbers, an even number of them, is a polygon (`class x1 y1 x2 y2 ...`, segmentation): it becomes the Box around its points, since joda has only Boxes. Any other line, or a class number with no name, stops the import and names the file and line. A Box reaching past the image is cut to it, and one with no area left is dropped, with a warning.

## What is read: COCO

A COCO file is strict about what is in it, and silent about where the images are.

- **Files**: every `.json` under FOLDER with `images` and `categories` lists. Each is one Split, named in its file name (`instances_val2017.json`) or else its folders (Roboflow's `valid/_annotations.coco.json`).
- **Labels**: the categories, in the order of their ids, matched by id and not by position: COCO's ids skip numbers. A category that holds the others (their `supercategory`) and has no annotations of its own is left out: Roboflow adds one, named after the dataset. `--labels` picks some of them.
- **Images**: `file_name` is relative to a folder COCO does not name. joda tries, in order, the file's own folder, an `images/` folder there, the folder above (and its `images/`), a folder named after the file (`instances_train2017.json`: `train2017/`), and FOLDER itself; else the one image under FOLDER with that name. Images listed but not found, and images under FOLDER listed in no file, are left out with a warning: in COCO the file is the dataset.
- **Annotations**: `bbox` is `[x, y, width, height]` in pixels from the top left, normalised by the image's `width` and `height`. Without a `bbox`, a polygon `segmentation` gives the Box around it; a mask (RLE) without a `bbox` stops the import. Crowd annotations (`iscrowd`) are left out with a warning: one Box around many objects teaches a model nothing about one. An annotation whose category is not in the file stops the import and says where.
- **An image with no annotations** is a Background image: the file lists it, and lists nothing on it. Every image of a file with no `annotations` at all, as COCO's `image_info` files for its test images, is Unannotated.

## How it is written

- **The images are copied** into `pool/` as `0001.jpg`, `0002.png`, and so on, in the dataset's own format, so a Pool never holds two images of the same name from different folders and nothing is lost to a new JPEG. With `--hardlink` they are hard links instead, which take no extra space; where a link cannot be made (another filesystem), the image is copied. A Pool image is only ever rewritten by replacing the file, never in place, so the dataset's own files stay as they are even when linked.
- **Upright**: an image with an EXIF rotation tag is made upright as it is imported, as annotate does on saving (ADR 0003). YOLO's numbers are measured on the upright image (Ultralytics reads it upright), so its Boxes stay as they are. COCO's are measured on the pixels its `width` and `height` describe: where those are the stored image's, rotated by 90 degrees from the upright one, the Boxes are turned with the image; where they are the upright image's, the Boxes stay. A rotation by 180 degrees or a mirroring keeps the size, so it cannot tell; COCO's own reading, the stored pixels, is taken. A rotated image no longer shares its file with the dataset.
- **The Manifest** gets a block for the import and one line per image with its source path, so `add-to-pool` never picks one of these images again from the dataset's folder.
- **The Project log** records an `init` event: where from, the format, and how many images were imported, annotated, Background and Unannotated.

## The Test reserve

A dataset's `test` Split is what its scores have been measured on, so it becomes the Test reserve: its annotated images are reserved, and the dataset's other annotated images are not. The reserve's share (`--reserve`) is then the test Split's own share of the images with Boxes, so the images annotated later keep it, unless `--reserve` is given. `--draw-reserve` draws a new Test reserve instead, as for annotated images in an adopted Pool (ADR 0008). A dataset without a `test` Split always gets a drawn one; its `val` Split is not used for it, since val is what training chose its best epoch on.

## Considered Options

- **Follow `data.yaml`'s `train`, `val` and `test` paths**: exact for Ultralytics' own datasets, but those paths are often absolute, on another machine, lists, or `.txt` files of image paths, and Roboflow and Darknet datasets have no `data.yaml` at all. The pairing rule is the same everywhere, so reading every image under FOLDER finds them all.
- **No label file as a Background image**, as Ultralytics trains on it: right for a finished dataset, wrong for one in progress, and wrong silently. An Unannotated image costs one look in annotate.
- **Import the images under a COCO dataset that no file lists**, as YOLO's unlabelled ones are imported Unannotated: but next to COCO files there are often other pictures (previews, visualisations), and the file is what says which images are the dataset's.
- **Refuse polygons**: they are common in Roboflow exports, and their Box is exactly the one a person would draw around the object. Keeping the polygons themselves is for when joda has more than Boxes.
- **Re-encode every image as JPEG**, as add-to-pool does: one format in every Pool, but a lossless PNG dataset would lose detail, and a hard link would be impossible.

## Consequences

- A Pool can hold images in every format joda reads (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), not only add-to-pool's `.jpg`. Images in other formats in the dataset are left out, with a warning.
- `init --from` needs a new or empty PROJECT; it never adopts a Pool.
- An import that stops part way leaves a `pool/` without a Metadata file and no `joda_project.json`; delete PROJECT and run it again.
