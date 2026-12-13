"""Colour-histogram and colour-moment features.

The vector describes *which colours are present* in an image, not where they
are. It combines:

* a per-channel histogram in HSV space (``bins`` bins x 3 channels),
* a joint hue-saturation histogram (``joint_bins`` x ``joint_bins``),
* the mean, standard deviation and skewness of each HSV channel.

Histograms are L1-normalised, so every histogram sums to one and the feature
does not depend on the number of pixels. TrashNet photographs use a light,
near-white background; those pixels are excluded by default so the descriptor
focuses on the object.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Load an image as a float32 RGB array in the range [0, 1].

    ``size`` is a ``(width, height)`` tuple, matching Pillow's convention.
    """
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size is not None:
            image = image.resize(size, Image.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB array in [0, 1] to HSV with all channels in [0, 1]."""
    rgb = np.asarray(rgb, dtype=np.float32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maximum = rgb.max(axis=-1)
    minimum = rgb.min(axis=-1)
    delta = maximum - minimum

    hue = np.zeros_like(maximum)
    chromatic = delta > 1e-8

    red_is_max = chromatic & (maximum == red)
    green_is_max = chromatic & (maximum == green) & ~red_is_max
    blue_is_max = chromatic & ~red_is_max & ~green_is_max

    hue[red_is_max] = (
        (green[red_is_max] - blue[red_is_max]) / delta[red_is_max]
    ) % 6.0
    hue[green_is_max] = (
        (blue[green_is_max] - red[green_is_max]) / delta[green_is_max] + 2.0
    )
    hue[blue_is_max] = (
        (red[blue_is_max] - green[blue_is_max]) / delta[blue_is_max] + 4.0
    )
    hue /= 6.0

    saturation = np.zeros_like(maximum)
    np.divide(delta, maximum, out=saturation, where=maximum > 1e-8)
    return np.stack([hue, saturation, maximum], axis=-1)


def foreground_mask(
    rgb: np.ndarray,
    value_threshold: float = 0.92,
    saturation_threshold: float = 0.06,
) -> np.ndarray:
    """Return a mask that excludes near-white background pixels.

    A pixel is treated as background when it is both bright (its smallest RGB
    channel is above ``value_threshold``) and almost grey (its saturation is
    below ``saturation_threshold``). If this removes almost the whole image,
    the full image is used instead.
    """
    minimum = rgb.min(axis=-1)
    maximum = rgb.max(axis=-1)
    saturation = np.zeros_like(maximum)
    np.divide(maximum - minimum, maximum, out=saturation, where=maximum > 0.0)

    background = (minimum >= value_threshold) & (
        saturation <= saturation_threshold
    )
    mask = ~background
    if mask.mean() < 0.05:
        return np.ones(rgb.shape[:2], dtype=bool)
    return mask


def _channel_moments(values: np.ndarray) -> tuple[float, float, float]:
    """Mean, standard deviation and skewness of a one-dimensional sample."""
    mean = float(values.mean())
    std = float(values.std())
    if std <= 1e-8:
        return mean, std, 0.0
    skew = float(np.mean(((values - mean) / std) ** 3))
    return mean, std, skew


def extract_color_features(
    rgb: np.ndarray,
    bins: int = 32,
    joint_bins: int = 16,
    use_mask: bool = True,
) -> np.ndarray:
    """Build the colour descriptor for one RGB image in [0, 1].

    Returns a float32 vector of length ``3 * bins + joint_bins ** 2 + 9``.
    """
    hsv = rgb_to_hsv(rgb)
    mask = foreground_mask(rgb) if use_mask else np.ones(rgb.shape[:2], bool)

    parts: list[np.ndarray] = []
    for channel in range(3):
        values = hsv[..., channel][mask]
        histogram, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
        histogram = histogram.astype(np.float32)
        histogram /= max(float(histogram.sum()), 1.0)
        parts.append(histogram)

    joint, _, _ = np.histogram2d(
        hsv[..., 0][mask],
        hsv[..., 1][mask],
        bins=joint_bins,
        range=((0.0, 1.0), (0.0, 1.0)),
    )
    joint = joint.astype(np.float32).ravel()
    joint /= max(float(joint.sum()), 1.0)
    parts.append(joint)

    moments = np.empty(9, dtype=np.float32)
    for channel in range(3):
        moments[3 * channel : 3 * channel + 3] = _channel_moments(
            hsv[..., channel][mask]
        )
    parts.append(moments)

    return np.concatenate(parts).astype(np.float32)


def color_feature_dimension(bins: int = 32, joint_bins: int = 16) -> int:
    """Length of the vector returned by :func:`extract_color_features`."""
    return 3 * bins + joint_bins * joint_bins + 9
