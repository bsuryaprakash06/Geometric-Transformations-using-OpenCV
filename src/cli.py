"""Command-line runner for basic and advanced OpenCV geometric transformations."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2

from src.transformations import (
    affine_transform_3pt,
    apply_radial_distortion,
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

OPERATIONS = (
    "translate",
    "scale",
    "shear",
    "reflect",
    "rotate",
    "rotate-bound",
    "crop",
    "affine",
    "perspective",
    "distortion",
    "all",
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the geometric transformations CLI."""
    parser = argparse.ArgumentParser(
        description="Apply basic and advanced 2D geometric transformations with OpenCV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("Kia.jpg"),
        help="Path to the input image (default: Kia.jpg).",
    )
    parser.add_argument(
        "--op",
        choices=OPERATIONS,
        default="all",
        help="Transformation to apply (default: all).",
    )
    parser.add_argument(
        "--angle",
        type=float,
        default=45.0,
        help="Rotation angle in degrees for rotate and rotate-bound (default: 45.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where transformed images are saved (default: output).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run selected geometric transformation(s) and save output images."""
    parser = build_parser()
    args = parser.parse_args(argv)

    image = load_image(args.input, grayscale=False)
    h, w = image.shape[:2]
    stem = args.input.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = OPERATIONS[:-1] if args.op == "all" else (args.op,)
    for op in selected:
        if op == "translate":
            result = translate_image(image, tx=100, ty=200)
        elif op == "scale":
            result = scale_image(image, fx=2.0, fy=1.0)
        elif op == "shear":
            result = shear_image(image, sx=0.5, sy=0.5)
        elif op == "reflect":
            result = reflect_image(image, flip_code=1)
        elif op == "rotate":
            result = rotate_image(image, angle=args.angle)
        elif op == "rotate-bound":
            result = rotate_bound(image, angle=args.angle)
        elif op == "crop":
            result = crop_image(image, x=0, y=0, w=min(200, w), h=min(150, h))
        elif op == "affine":
            src = [(0, 0), (w - 1, 0), (0, h - 1)]
            dst = [(int(w * 0.1), int(h * 0.15)), (int(w * 0.9), int(h * 0.05)), (int(w * 0.05), int(h * 0.9))]
            result = affine_transform_3pt(image, src, dst)
        elif op == "perspective":
            src = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
            dst = [(int(w * 0.12), int(h * 0.08)), (int(w * 0.88), int(h * 0.16)), (0, h - 1), (w - 1, int(h * 0.92))]
            result = perspective_transform(image, src, dst)
        elif op == "distortion":
            result = apply_radial_distortion(image, k1=0.25)
        else:
            continue
        cv2.imwrite(str(args.output_dir / f"{stem}_{op}.png"), result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
