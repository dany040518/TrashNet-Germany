#!/usr/bin/env python3
"""RGB conversion, 224x224 resizing, and ImageNet normalization utilities."""

import argparse
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image


DEFAULT_SIZE = 224
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
RESAMPLING = getattr(Image, "Resampling", Image)
BILINEAR = RESAMPLING.BILINEAR
ImageInput = Union[Image.Image, str, Path]


def to_rgb(image: ImageInput) -> Image.Image:
    """Return an independent RGB image, compositing transparency onto white."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            source = opened.copy()
    else:
        source = image.copy()

    has_transparency = "A" in source.getbands() or "transparency" in source.info
    if has_transparency:
        rgba = source.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return source.convert("RGB")


def _target_size(size: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(size, int):
        target = (size, size)
    else:
        if len(size) != 2:
            raise ValueError("size must be an integer or (width, height)")
        target = (int(size[0]), int(size[1]))
    if target[0] <= 0 or target[1] <= 0:
        raise ValueError("target dimensions must be positive")
    return target


def resize_rgb(
    image: ImageInput,
    size: Union[int, Tuple[int, int]] = DEFAULT_SIZE,
    mode: str = "bilinear",
) -> Image.Image:
    """Resize to (width, height) using bilinear stretch or mean-color letterbox."""
    rgb = to_rgb(image)
    target_width, target_height = _target_size(size)
    if mode == "bilinear":
        return rgb.resize((target_width, target_height), resample=BILINEAR)
    if mode != "letterbox":
        raise ValueError("mode must be 'bilinear' or 'letterbox'")

    scale = min(target_width / rgb.width, target_height / rgb.height)
    resized_width = max(1, min(target_width, round(rgb.width * scale)))
    resized_height = max(1, min(target_height, round(rgb.height * scale)))
    resized = rgb.resize((resized_width, resized_height), resample=BILINEAR)
    fill = tuple(int(round(value * 255)) for value in IMAGENET_MEAN)
    canvas = Image.new("RGB", (target_width, target_height), fill)
    offset = ((target_width - resized_width) // 2, (target_height - resized_height) // 2)
    canvas.paste(resized, offset)
    return canvas


def preprocess_image(
    image: ImageInput,
    size: Union[int, Tuple[int, int]] = DEFAULT_SIZE,
    resize_mode: str = "bilinear",
) -> np.ndarray:
    """Return ImageNet-normalized float32 CHW data in RGB channel order."""
    resized = resize_rgb(image, size=size, mode=resize_mode)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32, copy=False)


def denormalize_image(normalized: np.ndarray) -> np.ndarray:
    """Convert normalized CHW ImageNet data to an HWC uint8 RGB image."""
    values = np.asarray(normalized, dtype=np.float32)
    if values.ndim != 3 or values.shape[0] != 3:
        raise ValueError("expected a normalized CHW array with three channels")
    pixels = values * IMAGENET_STD[:, None, None] + IMAGENET_MEAN[:, None, None]
    pixels = np.clip(pixels, 0.0, 1.0)
    return np.transpose(np.rint(pixels * 255.0).astype(np.uint8), (1, 2, 0))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Optional image to preprocess.")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument(
        "--resize-mode",
        choices=("bilinear", "letterbox"),
        default="bilinear",
        help="Direct bilinear resize (default) or aspect-preserving letterbox.",
    )
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.image is None:
        print(
            "Preprocessing ready: RGB, {}x{}, ImageNet mean/std, {} resize.".format(
                args.size, args.size, args.resize_mode
            )
        )
        return 0
    result = preprocess_image(
        args.image, size=args.size, resize_mode=args.resize_mode
    )
    print(
        "Processed {} -> shape {}, dtype {}, range [{:.3f}, {:.3f}]".format(
            args.image,
            result.shape,
            result.dtype,
            float(result.min()),
            float(result.max()),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
