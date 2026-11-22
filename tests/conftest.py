from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def weights_cache(tmp_path_factory, monkeypatch) -> Path:
    """A Weights cache of the test's own (ADR 0018), never the real one in ~/.cache."""
    root = tmp_path_factory.mktemp("jdas_cache")
    monkeypatch.setenv("JDAS_CACHE", str(root))
    return root / "weights"


def make_image(folder: Path, name: str, size=(40, 30)) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "bmp": "BMP", "webp": "WEBP", "gif": "GIF"}[
        name.rsplit(".", 1)[1].lower()
    ]
    Image.new("RGB", size, "white").save(path, fmt)
    return path
