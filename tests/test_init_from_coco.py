"""`jdas init PROJECT --from FOLDER` with a COCO dataset (ADR 0040)."""

import json

import pytest
from conftest import make_image
from PIL import Image, ImageOps

from jdas.box import Box
from jdas.dataset_import import read_dataset, upright_box
from jdas.errors import JdasError
from jdas.manifest import read_manifest
from jdas.pool import Pool
from jdas.project import init_from_dataset

SIZE = (40, 30)  # every test image, as stored: 40 wide, 30 high


def coco(path, images, annotations=None, categories=None):
    """A COCO file; `images` are (id, file_name) pairs, all SIZE; annotations None leaves the key out."""
    data = {
        "images": [{"id": i, "file_name": name, "width": SIZE[0], "height": SIZE[1]} for i, name in images],
        "categories": categories or [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
    }
    if annotations is not None:
        data["annotations"] = [{"id": n, "iscrowd": 0, **a} for n, a in enumerate(annotations)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def box(image_id, category, x, y, w, h, **more):
    return {"image_id": image_id, "category_id": category, "bbox": [x, y, w, h], **more}


def roboflow_dataset(root):
    """train/, valid/ and test/, each a folder of images with its _annotations.coco.json."""
    categories = [{"id": 0, "name": "pets", "supercategory": "none"},
                  {"id": 1, "name": "cat", "supercategory": "pets"}, {"id": 2, "name": "dog", "supercategory": "pets"}]
    for split, names, annotations in [
        ("train", ["a.jpg", "empty.jpg"], [box(1, 1, 10, 6, 8, 6), box(1, 2, 0, 0, 40, 30, iscrowd=1)]),
        ("valid", ["b.jpg"], [box(1, 2, 20, 15, 10, 9)]),
        ("test", ["t.jpg"], [box(1, 1, 0, 0, 20, 15)]),
    ]:
        for name in names:
            make_image(root / split, name, SIZE)
        coco(root / split / "_annotations.coco.json", list(enumerate(names, start=1)), annotations, categories)
    return root


def found(dataset):
    return {image.source.name: (image.boxes, image.split) for image in dataset.images}


# --- reading ----------------------------------------------------------------------------------


def test_a_roboflow_coco_dataset_is_read_with_its_splits_boxes_and_background_images(tmp_path):
    dataset = read_dataset(roboflow_dataset(tmp_path / "data"))

    assert (dataset.format, dataset.labels) == ("coco", ["cat", "dog"])  # Roboflow's own "pets" left out
    images = found(dataset)
    assert images["a.jpg"] == ([Box("cat", 0.35, 0.3, 0.2, 0.2)], "train")
    assert images["empty.jpg"] == ([], "train")  # listed, with no annotations: a Background image
    assert images["b.jpg"][1] == "val" and images["t.jpg"][1] == "test"
    assert any("1 crowd annotation was left out (iscrowd)" in warning for warning in dataset.warnings)


def test_cocos_own_layout_finds_the_images_in_the_folder_named_after_the_file(tmp_path):
    root = tmp_path / "coco"
    make_image(root / "train2017", "000001.jpg", SIZE)
    make_image(root / "val2017", "000002.jpg", SIZE)
    coco(root / "annotations" / "instances_train2017.json", [(1, "000001.jpg")], [box(1, 2, 0, 0, 20, 15)])
    coco(root / "annotations" / "instances_val2017.json", [(5, "000002.jpg")], [])

    images = found(read_dataset(root))

    assert images == {"000001.jpg": ([Box("dog", 0.25, 0.25, 0.5, 0.5)], "train"), "000002.jpg": ([], "val")}


def test_category_ids_need_not_count_from_zero(tmp_path):
    root = tmp_path / "data"
    make_image(root, "a.jpg", SIZE)
    coco(root / "labels.json", [(1, "a.jpg")], [box(1, 90, 0, 0, 20, 15)],
         [{"id": 90, "name": "toothbrush"}, {"id": 3, "name": "car"}])

    dataset = read_dataset(root)

    assert dataset.labels == ["car", "toothbrush"]  # by id
    assert dataset.images[0].boxes == [Box("toothbrush", 0.25, 0.25, 0.5, 0.5)]


def test_a_file_without_annotations_lists_unannotated_images(tmp_path):
    root = tmp_path / "data"
    make_image(root / "images", "a.jpg", SIZE)
    coco(root / "image_info_test.json", [(1, "a.jpg")])

    [image] = read_dataset(root).images

    assert (image.boxes, image.split) == (None, "test")


def test_an_annotation_with_only_a_polygon_gets_the_box_around_it(tmp_path):
    root = tmp_path / "data"
    make_image(root, "a.jpg", SIZE)
    coco(root / "train.json", [(1, "a.jpg")],
         [{"image_id": 1, "category_id": 1, "segmentation": [[4, 3, 12, 3, 12, 9, 4, 9]]}])

    [found_box] = read_dataset(root).images[0].boxes

    assert (found_box.cx, found_box.cy, found_box.w, found_box.h) == pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_an_unknown_category_stops_the_import_and_says_where(tmp_path):
    root = tmp_path / "data"
    make_image(root, "a.jpg", SIZE)
    coco(root / "train.json", [(1, "a.jpg")], [box(1, 7, 0, 0, 10, 10)])

    with pytest.raises(JdasError, match=r"train.json: annotations\[0\]: category 7"):
        read_dataset(root)


def test_a_damaged_coco_file_says_what_is_missing(tmp_path):
    root = tmp_path / "data"
    make_image(root, "a.jpg", SIZE)
    (root / "train.json").write_text(json.dumps({"images": [{"id": 1}], "categories": []}))

    with pytest.raises(JdasError, match=r"images\[0\] needs id and file_name"):
        read_dataset(root, "coco")


def test_images_not_found_and_images_in_no_file_are_left_out_with_a_warning(tmp_path):
    root = tmp_path / "data"
    make_image(root, "a.jpg", SIZE)
    make_image(root, "stray.jpg", SIZE)
    coco(root / "train.json", [(1, "a.jpg"), (2, "gone.jpg")], [])

    dataset = read_dataset(root)

    assert [image.source.name for image in dataset.images] == ["a.jpg"]
    assert any("1 image was listed in the COCO files but not found" in w for w in dataset.warnings)
    assert any("1 image under" in w and "is listed in no COCO file, and was left out" in w for w in dataset.warnings)


# --- EXIF rotation ----------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", range(1, 9))
def test_a_box_on_the_stored_pixels_turns_with_the_image_as_pil_turns_it(orientation):
    stored = Image.new("RGB", (40, 30), "white")
    stored.paste((255, 0, 0), (4, 3, 12, 9))  # a red patch: x 4-12, y 3-9
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored.info["exif"] = exif.tobytes()
    stored.getexif()[0x0112] = orientation

    upright = ImageOps.exif_transpose(stored)
    red = [(x, y) for x in range(upright.width) for y in range(upright.height)
           if upright.getpixel((x, y)) == (255, 0, 0)]
    xs, ys = [x for x, _ in red], [y for _, y in red]
    turned = upright_box(Box("cat", 8 / 40, 6 / 30, 8 / 40, 6 / 30), orientation)

    w, h = upright.size
    expected = ((min(xs) + max(xs) + 1) / 2 / w, (min(ys) + max(ys) + 1) / 2 / h,
                (max(xs) + 1 - min(xs)) / w, (max(ys) + 1 - min(ys)) / h)
    assert (turned.cx, turned.cy, turned.w, turned.h) == pytest.approx(expected)


def rotated_image(path, size_in_json):
    """A stored 40x30 image tagged to turn 90 degrees clockwise, red where the box is, and its COCO file."""
    stored = Image.new("RGB", SIZE, "white")
    stored.paste((255, 0, 0), (4, 3, 12, 9))
    exif = Image.Exif()
    exif[0x0112] = 6
    path.parent.mkdir(parents=True, exist_ok=True)
    stored.save(path, exif=exif.tobytes())
    data = coco(path.parent / "train.json", [(1, path.name)], [box(1, 1, 4, 3, 8, 6)])
    entry = json.loads(data.read_text())
    entry["images"][0]["width"], entry["images"][0]["height"] = size_in_json
    data.write_text(json.dumps(entry))


def red_under_box(project):
    pool = Pool.open(project / "pool")
    [name] = pool.images()
    [found_box] = pool.annotation(name)
    with Image.open(project / "pool" / name) as image:
        upright = image.convert("RGB")
        return upright.size, upright.getpixel((int(found_box.cx * upright.width), int(found_box.cy * upright.height)))


def test_boxes_on_the_stored_pixels_of_a_rotated_image_turn_with_it(tmp_path):
    rotated_image(tmp_path / "data" / "a.jpg", SIZE)  # COCO's size is the stored one: Boxes on stored pixels

    init_from_dataset(tmp_path / "cats", tmp_path / "data")

    size, colour = red_under_box(tmp_path / "cats")
    assert size == (30, 40) and colour[0] > 200 > colour[1]


def test_boxes_on_the_upright_image_stay_as_they_are(tmp_path):
    rotated_image(tmp_path / "data" / "a.jpg", (30, 40))  # COCO's size is the upright one
    entry = json.loads((tmp_path / "data" / "train.json").read_text())
    entry["annotations"][0]["bbox"] = [21, 4, 6, 8]  # where the red patch is once turned 90 degrees clockwise
    (tmp_path / "data" / "train.json").write_text(json.dumps(entry))

    init_from_dataset(tmp_path / "cats", tmp_path / "data")

    size, colour = red_under_box(tmp_path / "cats")
    assert size == (30, 40) and colour[0] > 200 > colour[1]


# --- the Project ------------------------------------------------------------------------------


def test_init_from_a_coco_dataset_makes_its_test_split_the_test_reserve(tmp_path):
    source = roboflow_dataset(tmp_path / "data")

    report = init_from_dataset(tmp_path / "cats", source)

    pool = Pool.open(tmp_path / "cats" / "pool")
    names = {s.rsplit("/", 1)[1]: n for n, s in read_manifest(tmp_path / "cats" / "pool").items()}
    assert (report.format, report.images, report.annotated, report.background) == ("coco", 4, 3, 1)
    assert pool.labels == ["cat", "dog"]
    assert pool.reserved() == {names["t.jpg"]}
    assert pool.annotation(names["a.jpg"]) == [Box("cat", 0.35, 0.3, 0.2, 0.2)]
