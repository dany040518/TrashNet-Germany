"""Histogram of Oriented Gradients (HOG) shape features.

HOG describes local edge directions. The image is converted to grayscale,
resized to a fixed size, split into square cells, and each cell gets a
histogram of gradient orientations weighted by gradient magnitude. Neighbouring
cells are grouped into blocks and normalised so the descriptor is less
sensitive to lighting and contrast.

This is a small NumPy implementation of the same idea as
``skimage.feature.hog``. It avoids a scikit-image dependency (no Python 3.15
wheel at the time of writing) and makes the parameters explicit.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image in [0, 1] to grayscale using ITU-R BT.601 weights."""
    rgb = np.asarray(rgb, dtype=np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _resize(gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a grayscale array to ``(width, height)`` using bilinear sampling."""
    image = Image.fromarray((np.clip(gray, 0.0, 1.0) * 255).astype(np.uint8))
    image = image.resize(size, Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def hog_features(
    rgb: np.ndarray,
    size: tuple[int, int] = (128, 128),
    orientations: int = 9,
    cell_size: int = 16,
    block_cells: int = 2,
    block_norm: str = "L2-Hys",
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Compute a HOG descriptor for one RGB image in [0, 1].

    Default parameters (128 x 128 image, 16 x 16 cells, 2 x 2 blocks) produce
    ``7 * 7 * 2 * 2 * 9 = 1764`` features.
    """
    gray = _resize(rgb_to_gray(rgb), size)
    height, width = gray.shape
    if height % cell_size or width % cell_size:
        raise ValueError(
            "image size must be divisible by cell_size: "
            f"{size=} {cell_size=}"
        )

    # Central differences; np.gradient returns (d/dy, d/dx).
    gradient_y, gradient_x = np.gradient(gray)
    magnitude = np.hypot(gradient_x, gradient_y)
    # Unsigned orientation: 0 and 180 degrees are the same edge direction.
    orientation = np.mod(np.arctan2(gradient_y, gradient_x), np.pi)

    cells_y = height // cell_size
    cells_x = width // cell_size
    bin_width = np.pi / orientations
    bin_index = np.minimum(
        (orientation / bin_width).astype(np.int16), orientations - 1
    )

    histograms = np.zeros(
        (cells_y, cells_x, orientations), dtype=np.float32
    )
    magnitudes = magnitude.reshape(cells_y, cell_size, cells_x, cell_size)
    indices = bin_index.reshape(cells_y, cell_size, cells_x, cell_size)
    for cell_y in range(cells_y):
        for cell_x in range(cells_x):
            histograms[cell_y, cell_x] = np.bincount(
                indices[cell_y, :, cell_x, :].ravel(),
                weights=magnitudes[cell_y, :, cell_x, :].ravel(),
                minlength=orientations,
            )

    blocks: list[np.ndarray] = []
    for block_y in range(cells_y - block_cells + 1):
        for block_x in range(cells_x - block_cells + 1):
            block = histograms[
                block_y : block_y + block_cells,
                block_x : block_x + block_cells,
            ].ravel()
            if block_norm == "L1":
                norm = float(np.abs(block).sum()) + epsilon
            elif block_norm in ("L2", "L2-Hys"):
                norm = np.sqrt(float(np.dot(block, block)) + epsilon**2)
            else:
                raise ValueError(f"unsupported block_norm: {block_norm!r}")
            block = block / norm
            if block_norm == "L2-Hys":
                block = np.minimum(block, 0.2)
                norm = np.sqrt(float(np.dot(block, block)) + epsilon**2)
                block = block / norm
            blocks.append(block)

    return np.concatenate(blocks).astype(np.float32)


def hog_feature_dimension(
    size: tuple[int, int] = (128, 128),
    orientations: int = 9,
    cell_size: int = 16,
    block_cells: int = 2,
) -> int:
    """Length of the vector returned by :func:`hog_features`."""
    cells_y = size[1] // cell_size
    cells_x = size[0] // cell_size
    blocks_y = cells_y - block_cells + 1
    blocks_x = cells_x - block_cells + 1
    return blocks_y * blocks_x * block_cells * block_cells * orientations
