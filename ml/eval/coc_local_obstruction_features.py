"""Single-image patch descriptors on a registered camera footprint."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

SIZE = 512
STEP = 4
PATCH_COLUMNS = (
    "luma",
    "chroma",
    "red_minus_blue",
    "bright_clip",
    "dark_clip",
    *(
        f"{name}_{scale}"
        for scale in ("fine", "coarse")
        for name in (
            "mean",
            "relative_std",
            "bright_residual",
            "dark_residual",
            "relative_gradient",
            "mean_chroma",
        )
    ),
)
POSITION_COLUMNS = ("x", "y", "radial", "edge_distance", *(f"rbf_{i}" for i in range(16)))


def seed(name):
    return int.from_bytes(hashlib.sha256(("ibr111-local-patches/" + name).encode()).digest()[:8], "big")


def lattice(active, name):
    """One native pixel per 4x4 footprint tile, with a capture-keyed phase."""
    if active.shape != (SIZE, SIZE) or active.dtype != bool:
        raise ValueError("Expected a native boolean camera footprint")
    dy, dx = divmod(seed(name) % (STEP * STEP), STEP)
    y, x = np.nonzero(active[dy::STEP, dx::STEP])
    return STEP * y + dy, STEP * x + dx


def patch_channels(rgb, active, widths, spacing):
    """Masked two-scale descriptors. Excluded image content contributes no signal."""
    red, green, blue = np.moveaxis(np.asarray(rgb, np.float32) / 255, -1, 0)
    luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    brightest = np.maximum(np.maximum(red, green), blue)
    darkest = np.minimum(np.minimum(red, green), blue)
    chroma = (brightest - darkest) / (0.05 + brightest)
    yield from (luma, chroma, red - blue, darkest >= 245 / 255, brightest <= 18 / 255)

    gradient = np.zeros_like(luma)
    neighbors = np.zeros_like(luma)
    for axis in (0, 1):
        field = luma.T if axis else luma
        mask = active.T if axis else active
        mag = gradient.T if axis else gradient
        count = neighbors.T if axis else neighbors
        pair = mask[1:] & mask[:-1]
        contrast = np.abs(field[1:] - field[:-1]) * pair
        for section in (slice(1, None), slice(None, -1)):
            mag[section] += contrast
            count[section] += pair
    gradient /= spacing * np.maximum(neighbors, 1)

    for width in widths:
        support = uniform_filter(active.astype(np.float32), size=width, mode="constant")
        support = np.maximum(support, 1 / width**2)

        def mean(z, width=width, support=support):
            return uniform_filter(z * active, size=width, mode="constant") / support

        avg = mean(luma)
        std = np.sqrt(np.maximum(0, mean(luma * luma) - avg * avg))
        residual = (luma - avg) / (0.03 + avg)
        yield from (
            avg,
            std / (0.03 + avg),
            mean(np.maximum(residual, 0)),
            mean(np.maximum(-residual, 0)),
            mean(gradient) / (0.03 + avg),
            mean(chroma),
        )


def features(rgb, active, name, distance):
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8 or distance.shape != active.shape:
        raise ValueError("Expected native colour and geometry")
    y, x = lattice(active, name)
    # Geometry is already registered in 4x4 native blocks. Copying this grid
    # to 512 and then sampling gives the exact same active-cell population.
    grid = active[::STEP, ::STEP]
    if not np.array_equal(active, grid.repeat(STEP, 0).repeat(STEP, 1)):
        raise ValueError("Unexpected mask registration")
    reduced = rgb.reshape(SIZE // STEP, STEP, SIZE // STEP, STEP, 3).mean((1, 3), dtype=np.float32)
    channels = list(patch_channels(rgb, active, (11, 27), 1))
    native = np.column_stack([a[y, x] for a in channels]).astype(np.float32)
    pooled = np.array([[a[active].mean(dtype=np.float64) for a in channels]], np.float32)
    coarse = np.column_stack(
        [a[y // STEP, x // STEP] for a in patch_channels(reduced, grid, (3, 7), STEP)]
    ).astype(np.float32)

    nx, ny = (x + 0.5) / SIZE, (y + 0.5) / SIZE
    grid_centers = (0.125, 0.375, 0.625, 0.875)
    position = np.column_stack(
        (
            nx,
            ny,
            np.hypot(nx - 0.5, ny - 0.5),
            distance[y, x] / SIZE,
            *(
                np.exp(-((nx - gx) ** 2 + (ny - gy) ** 2) / (2 * 0.16**2))
                for gy in grid_centers
                for gx in grid_centers
            ),
        )
    ).astype(np.float32)
    return (y, x), {"native": native, "coarse128": coarse, "pooled": pooled, "position": position}


def footprint_distance(active):
    return distance_transform_edt(np.pad(active, 1))[1:-1, 1:-1]
