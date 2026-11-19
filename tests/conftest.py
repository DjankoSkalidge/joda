from pathlib import Path

from PIL import Image


def make_image(folder: Path, name: str, size=(40, 30)) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "bmp": "BMP", "webp": "WEBP", "gif": "GIF"}[
        name.rsplit(".", 1)[1].lower()
    ]
    Image.new("RGB", size, "white").save(path, fmt)
    return path
