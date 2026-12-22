"""Unit tests for basic and advanced OpenCV geometric transformations."""

from pathlib import Path

import numpy as np
import pytest

from src.cli import main as cli_main
from src.transformations import (
    affine_transform_3pt,
    apply_radial_distortion,
    compare_interpolations,
    crop_image,
    load_image,
    perspective_transform,
    reflect_image,
    rotate_bound,
    rotate_image,
    scale_image,
    shear_image,
    translate_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = REPO_ROOT / "Kia.jpg"


@pytest.fixture
def sample_img() -> np.ndarray:
    return load_image(SAMPLE_IMAGE, grayscale=False)


def test_load_missing_image_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")


def test_translate_and_shear_preserve_dtype(sample_img):
    translated = translate_image(sample_img, tx=50, ty=80)
    sheared = shear_image(sample_img, sx=0.3, sy=0.2)
    assert translated.shape == sample_img.shape
    assert sheared.shape == sample_img.shape
    assert translated.dtype == np.uint8
    assert sheared.dtype == np.uint8
    assert not np.array_equal(translated, sample_img)


def test_scale_and_interpolations(sample_img):
    scaled = scale_image(sample_img, fx=2.0, fy=0.5)
    assert scaled.shape[1] == sample_img.shape[1] * 2
    assert scaled.shape[0] == sample_img.shape[0] // 2

    with pytest.raises(ValueError, match="positive"):
        scale_image(sample_img, fx=0, fy=1.0)

    small = sample_img[:40, :40]
    compared = compare_interpolations(small, scale_factor=2.0)
    assert set(compared.keys()) == {"nearest", "linear", "cubic", "lanczos4"}
    for arr in compared.values():
        assert arr.shape == (80, 80, 3)


def test_reflect_flip_codes_and_validation(sample_img):
    flipped = reflect_image(sample_img, flip_code=1)
    assert np.array_equal(flipped, sample_img[:, ::-1, :])

    with pytest.raises(ValueError, match="flip_code"):
        reflect_image(sample_img, flip_code=2)


def test_rotate_and_rotate_bound(sample_img):
    rotated = rotate_image(sample_img, angle=45.0)
    bound = rotate_bound(sample_img, angle=45.0)
    assert rotated.shape == sample_img.shape
    assert bound.shape[0] > sample_img.shape[0]
    assert bound.shape[1] > sample_img.shape[1]


def test_crop_bounds_validation(sample_img):
    cropped = crop_image(sample_img, x=10, y=20, w=100, h=80)
    assert cropped.shape == (80, 100, 3)
    with pytest.raises(ValueError, match="bounds"):
        crop_image(sample_img, x=0, y=0, w=sample_img.shape[1] + 10, h=50)


def test_affine_and_perspective_transforms(sample_img):
    h, w = sample_img.shape[:2]
    src3 = [(0, 0), (w - 1, 0), (0, h - 1)]
    dst3 = [(20, 30), (w - 20, 10), (10, h - 20)]
    affined = affine_transform_3pt(sample_img, src3, dst3)
    assert affined.shape == sample_img.shape

    src4 = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    dst4 = [(30, 20), (w - 30, 40), (0, h - 1), (w - 1, h - 20)]
    warped = perspective_transform(sample_img, src4, dst4)
    assert warped.shape == sample_img.shape

    with pytest.raises(ValueError, match="3 source"):
        affine_transform_3pt(sample_img, src4, dst3)
    with pytest.raises(ValueError, match="4 source"):
        perspective_transform(sample_img, src3, dst4)


def test_radial_distortion_barrel_and_identity(sample_img):
    identity = apply_radial_distortion(sample_img, k1=0.0)
    barrel = apply_radial_distortion(sample_img, k1=0.3)
    assert np.array_equal(identity, sample_img)
    assert barrel.shape == sample_img.shape
    assert not np.array_equal(barrel, sample_img)


def test_cli_writes_outputs(tmp_path: Path):
    exit_code = cli_main(["--input", str(SAMPLE_IMAGE), "--op", "all", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    for op in ("translate", "scale", "shear", "reflect", "rotate", "rotate-bound", "crop", "affine", "perspective", "distortion"):
        assert (tmp_path / f"Kia_{op}.png").is_file()
