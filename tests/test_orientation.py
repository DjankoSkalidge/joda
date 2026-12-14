import stat
from pathlib import Path

from PIL import Image

from joda.orientation import normalize_orientation

ORIENTATION = 0x0112
MAKE = 0x010F


def make_half_red_half_blue(path: Path, orientation: int | None, fmt="JPEG", **options) -> None:
    """A 40x20 image: left half red, right half blue."""
    image = Image.new("RGB", (40, 20), "blue")
    image.paste((255, 0, 0), (0, 0, 20, 20))
    exif = Image.Exif()
    exif[MAKE] = "TestCam"
    if orientation is not None:
        exif[ORIENTATION] = orientation
    image.save(path, fmt, exif=exif.tobytes(), quality=95, **options)


def is_red(pixel) -> bool:
    r, g, b = pixel[:3]
    return r > 200 and g < 60 and b < 60


def test_rotated_image_is_rewritten_upright_without_orientation_tag(tmp_path):
    path = tmp_path / "phone.jpg"
    # Orientation 6: the viewer must rotate 90° clockwise, so the left (red)
    # half ends up on top and the 40x20 image becomes 20x40.
    make_half_red_half_blue(path, orientation=6)

    assert normalize_orientation(path) is True

    with Image.open(path) as image:
        assert image.size == (20, 40)
        assert is_red(image.getpixel((10, 5)))
        assert not is_red(image.getpixel((10, 35)))
        assert ORIENTATION not in image.getexif()


def test_image_without_rotating_tag_is_left_byte_for_byte(tmp_path):
    no_tag = tmp_path / "plain.jpg"
    upright_tag = tmp_path / "upright.jpg"
    png = tmp_path / "plain.png"
    make_half_red_half_blue(no_tag, orientation=None)
    make_half_red_half_blue(upright_tag, orientation=1)
    Image.new("RGB", (10, 10), "white").save(png)
    before = {p: p.read_bytes() for p in (no_tag, upright_tag, png)}

    for path in before:
        assert normalize_orientation(path) is False

    assert {p: p.read_bytes() for p in before} == before


def test_rewrite_keeps_other_exif_data(tmp_path):
    path = tmp_path / "phone.jpg"
    make_half_red_half_blue(path, orientation=8)

    normalize_orientation(path)

    with Image.open(path) as image:
        assert image.getexif()[MAKE] == "TestCam"
        assert image.format == "JPEG"


def test_rotated_png_is_also_normalized(tmp_path):
    path = tmp_path / "scan.png"
    make_half_red_half_blue(path, orientation=3, fmt="PNG")  # 180°

    assert normalize_orientation(path) is True

    with Image.open(path) as image:
        assert image.size == (40, 20)
        assert is_red(image.getpixel((35, 10)))  # red half now on the right
        assert ORIENTATION not in image.getexif()


def test_rotated_lossless_webp_stays_lossless(tmp_path):
    path = tmp_path / "shot.webp"
    make_half_red_half_blue(path, orientation=6, fmt="WEBP", lossless=True)

    assert normalize_orientation(path) is True

    assert b"VP8L" in path.read_bytes()
    with Image.open(path) as image:
        assert image.size == (20, 40)
        assert image.getpixel((10, 5))[:3] == (255, 0, 0)  # exact: nothing was lost
        assert ORIENTATION not in image.getexif()


def test_rotated_lossy_webp_is_rewritten_lossy(tmp_path):
    path = tmp_path / "shot.webp"
    make_half_red_half_blue(path, orientation=6, fmt="WEBP")

    assert normalize_orientation(path) is True

    assert b"VP8L" not in path.read_bytes()
    with Image.open(path) as image:
        assert image.format == "WEBP"
        assert image.size == (20, 40)
        assert is_red(image.getpixel((10, 5)))


def test_a_rewritten_image_keeps_its_permissions(tmp_path):
    path = tmp_path / "phone.jpg"
    make_half_red_half_blue(path, orientation=6)
    path.chmod(0o664)

    assert normalize_orientation(path) is True

    assert stat.S_IMODE(path.stat().st_mode) == 0o664
