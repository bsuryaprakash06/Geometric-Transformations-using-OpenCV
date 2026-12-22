"""Core 2D geometric transformations (basic and advanced) using OpenCV."""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

INTERPOLATION_METHODS: Dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos4": cv2.INTER_LANCZOS4,
}


def load_image(path: Union[str, Path], grayscale: bool = False) -> np.ndarray:
    """Load an image from disk after validating that the file exists."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(image_path), flag)
    if image is None:
        raise ValueError(f"Failed to decode image file: {image_path}")
    return image


def _ensure_image(image: np.ndarray) -> Tuple[int, int]:
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    return int(image.shape[0]), int(image.shape[1])


def translate_image(
    image: np.ndarray,
    tx: float = 100.0,
    ty: float = 200.0,
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Shift an image horizontally by tx and vertically by ty pixels."""
    height, width = _ensure_image(image)
    dsize = output_size if output_size is not None else (width, height)
    matrix = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(image, matrix, dsize)


def scale_image(
    image: np.ndarray,
    fx: float = 2.0,
    fy: float = 1.0,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Scale an image by factors fx and fy."""
    _ensure_image(image)
    if fx <= 0 or fy <= 0:
        raise ValueError("Scaling factors fx and fy must be positive.")
    return cv2.resize(image, None, fx=fx, fy=fy, interpolation=interpolation)


def shear_image(
    image: np.ndarray,
    sx: float = 0.5,
    sy: float = 0.5,
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Apply horizontal (sx) and vertical (sy) shear deformation."""
    height, width = _ensure_image(image)
    dsize = output_size if output_size is not None else (width, height)
    matrix = np.float32([[1, sx, 0], [sy, 1, 0]])
    return cv2.warpAffine(image, matrix, dsize)


def reflect_image(image: np.ndarray, flip_code: int = 1) -> np.ndarray:
    """Reflect an image horizontally (1), vertically (0), or on both axes (-1)."""
    _ensure_image(image)
    if flip_code not in (-1, 0, 1):
        raise ValueError("flip_code must be -1 (both), 0 (vertical), or 1 (horizontal).")
    return cv2.flip(image, flip_code)


def rotate_image(
    image: np.ndarray,
    angle: float = 45.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Rotate an image about its center while preserving original canvas bounds."""
    height, width = _ensure_image(image)
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    return cv2.warpAffine(image, matrix, (width, height))


def rotate_bound(image: np.ndarray, angle: float = 45.0) -> np.ndarray:
    """Rotate an image without clipping by expanding the destination bounding box."""
    height, width = _ensure_image(image)
    center_x, center_y = width / 2.0, height / 2.0
    matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))

    matrix[0, 2] += (new_width / 2.0) - center_x
    matrix[1, 2] += (new_height / 2.0) - center_y
    return cv2.warpAffine(image, matrix, (new_width, new_height))


def crop_image(
    image: np.ndarray,
    x: int = 0,
    y: int = 0,
    w: int = 200,
    h: int = 150,
) -> np.ndarray:
    """Extract a rectangular region of interest (ROI) using array slicing."""
    height, width = _ensure_image(image)
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError("Crop rectangle must lie within image bounds with positive size.")
    return image[y : y + h, x : x + w].copy()


def affine_transform_3pt(
    image: np.ndarray,
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Apply an affine warp defined by three source and three destination points."""
    height, width = _ensure_image(image)
    src = np.float32(src_points)
    dst = np.float32(dst_points)
    if src.shape != (3, 2) or dst.shape != (3, 2):
        raise ValueError("Affine transform requires exactly 3 source and 3 destination (x, y) points.")
    dsize = output_size if output_size is not None else (width, height)
    matrix = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(image, matrix, dsize)


def perspective_transform(
    image: np.ndarray,
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Apply a projective homography warp defined by four corresponding point pairs."""
    height, width = _ensure_image(image)
    src = np.float32(src_points)
    dst = np.float32(dst_points)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Perspective transform requires exactly 4 source and 4 destination (x, y) points.")
    dsize = output_size if output_size is not None else (width, height)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, dsize)


def compare_interpolations(
    image: np.ndarray,
    scale_factor: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Resize an image with four interpolation kernels for visual/quality comparison."""
    _ensure_image(image)
    if scale_factor <= 0:
        raise ValueError("scale_factor must be positive.")
    return {
        name: cv2.resize(image, None, fx=scale_factor, fy=scale_factor, interpolation=flag)
        for name, flag in INTERPOLATION_METHODS.items()
    }


def apply_radial_distortion(
    image: np.ndarray,
    k1: float = 0.25,
    k2: float = 0.0,
) -> np.ndarray:
    """Apply non-linear radial barrel (k1 > 0) or pincushion (k1 < 0) distortion via cv2.remap."""
    height, width = _ensure_image(image)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    x_norm = (np.arange(width, dtype=np.float32) - cx) / max(cx, 1.0)
    y_norm = (np.arange(height, dtype=np.float32) - cy) / max(cy, 1.0)
    xv, yv = np.meshgrid(x_norm, y_norm)

    r2 = xv * xv + yv * yv
    factor = 1.0 + k1 * r2 + k2 * (r2 * r2)
    map_x = (xv * factor * cx + cx).astype(np.float32)
    map_y = (yv * factor * cy + cy).astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
