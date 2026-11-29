from pathlib import Path

import pytest
from PIL import Image

from aads.data.datasets import CropDataset


def test_decode_applies_exif_orientation_and_returns_rgb(tmp_path: Path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise on display
    Image.new("L", (40, 20), color=128).save(path, exif=exif)

    decoded = CropDataset._decode_image(path)

    assert decoded.mode == "RGB"
    assert decoded.size == (20, 40)


def test_decode_rejects_a_file_that_is_not_an_image(tmp_path: Path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")

    with pytest.raises(OSError):
        CropDataset._decode_image(path)
