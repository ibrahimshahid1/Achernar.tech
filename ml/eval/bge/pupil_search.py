"""Offline search for a field of similar, resolved hollow stellar pupils.

Return shape hypotheses, never a focus position. Three bright nonstellar
shells can pass all single-frame checks. Compare independent exposures
at different focus stations to distinguish static shapes.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from . import metrics

RADII = (17, 21, 26, 32, 39, 48)
ANGLES = np.arange(48) * (2 * np.pi / 48)
C, S = np.cos(ANGLES), np.sin(ANGLES)
DIR = np.column_stack([np.ones(48), C, S])


def _candidates(image, noise):
    # Zero DC, radially symmetric filter rejects an affine ramp. Score a
    # high annulus against both a dark center and a surrounding collar.
    response = np.full_like(image, -np.inf)
    scales = np.zeros_like(image)
    for radius in RADII:
        half = int(np.ceil(1.26 * radius))
        y, x = np.mgrid[-half : half + 1, -half : half + 1]
        r = np.hypot(x, y) / radius

        def unit(mask):
            return mask.astype(np.float32) / mask.sum(dtype=np.float32)

        kernel = unit((r > 0.46) & (r < 0.91)) - 0.5 * unit(r < 0.21) - 0.5 * unit((r > 1.09) & (r < 1.26))
        v = signal.fftconvolve(image, kernel, mode="same")
        v[:half] = v[-half:] = -np.inf
        v[:, :half] = v[:, -half:] = -np.inf
        improve = v > response
        scales[improve] = radius
        response[improve] = v[improve]
    y, x = np.nonzero((response > 2 * noise) & (response == ndimage.maximum_filter(response, 13)))
    selected = []
    for i in np.argsort(-response[y, x])[:300]:
        u, v = x[i], y[i]
        r = scales[v, u]
        if not any(np.hypot(s - u, t - v) < 0.75 * max(r, w) for s, t, w in selected):
            selected.append((int(u), int(v), float(r)))
    return selected


def _measure(image, bad, noise, x, y, r):
    """Fit a common circular edge, then integrate the radial median profile."""

    def sample(radii):
        a = x + radii[:, None] * C
        b = y + radii[:, None] * S
        if min(a.min(), b.min(), image.shape[1] - 1 - a.max(), image.shape[0] - 1 - b.max()) < 1:
            return None
        # Reject every contributing pixel, even outside the final circle
        # during the wider, provisional edge fit.
        if ndimage.map_coordinates(bad, [b, a], order=1, output=np.float32, prefilter=False).any():
            return None
        return ndimage.map_coordinates(image, [b, a], order=1, prefilter=False)

    # The first angular harmonic of the edge distance estimates the
    # center offset. Trim inconsistent sectors and repeat about the update.
    initial = r
    for _ in range(2):
        radial = np.arange(0.65 * r, 1.36 * r, 0.5)
        levels = sample(radial)
        if levels is None:
            return
        grad = -ndimage.gaussian_filter1d(levels, 3, axis=0, order=1)
        peaks = grad.argmax(axis=0)
        ok = (peaks >= 3) & (peaks < len(radial) - 3) & (grad.max(0) > 0.24 * noise)
        if ok.sum() < 32:
            return
        edges = radial[peaks]
        for iteration in range(3):
            fit = np.linalg.lstsq(DIR[ok], edges[ok], rcond=None)[0]
            ok &= abs(edges - DIR @ fit) < max(2.0, 0.085 * r)
            if ok.sum() < 32:
                return
        r = float(fit[0])
        x += float(fit[1])
        y += float(fit[2])
        if abs(r / initial - 1) > 0.28 or not 15 <= r <= 52:
            return
    # Reject any masked pixels within the actual measurement circle.
    reach = 1.2 * r + 1.0
    cy, cx = round(y), round(x)
    half = int(np.ceil(reach)) + 1
    if min(cx, cy, image.shape[1] - 1 - cx, image.shape[0] - 1 - cy) < half:
        return
    cut = np.s_[cy - half : cy + half + 1, cx - half : cx + half + 1]
    if bad[cut].any():
        yy, xx = np.mgrid[cut]
        if (bad[cut] & (np.hypot(xx - x, yy - y) <= reach)).any():
            return
    radial = np.arange(0.25, 1.21 * r, 0.5)
    levels = sample(radial)
    if levels is None:
        return
    ring = np.median(levels[(radial > 0.51 * r) & (radial < 0.84 * r)], axis=0)
    inner = np.median(levels[radial < 0.16 * r], axis=0)
    outer = np.median(levels[radial > 1.11 * r], axis=0)
    gap = ring - 0.5 * (inner + outer)
    if (
        np.count_nonzero(gap > 2 * noise) < 38
        or np.median(ring - inner) < 3 * noise
        or np.median(ring - outer) < 3 * noise
    ):
        return
    # Signed cumulative flux in half-pixel radial bins. The azimuthal
    # median suppresses isolated peaks but can bias asymmetric profiles.
    photo = np.median(levels, axis=1) - np.median(outer)
    within = radial <= 1.12 * r
    edges = 0.5 * np.arange(1, within.sum() + 1)
    flux = np.cumsum((photo * radial)[within])
    if flux[-1] <= 0:
        return
    index = int(np.argmax(flux >= 0.5 * flux[-1]))
    if not 0 < index < len(edges):
        return
    hfr = float(np.interp(0.5 * flux[-1], flux[index - 1 : index + 1], edges[index - 1 : index + 1]))
    if not 0.62 * r <= hfr <= 0.88 * r:
        return
    return {
        "x": x,
        "y": y,
        "r": r,
        "hfr_px": hfr,
        "sectors": int(ok.sum()),
        "snr": float(np.median(gap) / noise),
    }


def detect(image, bad):
    """Return supported hypotheses and count before the field agreement test.

    Both arrays must be on the same detector grid. The supplied mask must
    include saturation, edge and bad-pixel exclusions. A fit cannot use
    masked support. The count is independent of the live detector's cap.
    """
    data = np.asarray(image, np.float32)
    if data.ndim != 2 or np.shape(bad) != data.shape or np.asarray(bad).dtype != np.bool_:
        raise ValueError("Expected an image and a matching Boolean mask")
    invalid = bad | ~np.isfinite(data)
    if min(data.shape) < 64 or invalid.mean() > 0.35:
        return [], 0
    z = data.copy()
    z[invalid] = 0
    h, w = 2 * (data.shape[0] // 2), 2 * (data.shape[1] // 2)
    a = z[:h, :w]
    diff = (a[::2, ::2] - a[1::2, ::2] - a[::2, 1::2] + a[1::2, 1::2]) * 0.5
    covered = ~invalid[:h, :w].reshape(h // 2, 2, w // 2, 2).any((1, 3))
    if not covered.any():
        return [], 0
    noise = float(np.median(abs(diff[covered])) / 0.67449)
    if not np.isfinite(noise) or noise <= 0:
        return [], 0
    z -= np.median(z[~invalid])
    z[invalid] = 0
    found = []
    for x, y, r in _candidates(np.clip(z, -40 * noise, 60 * noise), noise):
        item = _measure(z, invalid, noise, x, y, r)
        if item is not None:
            found.append(item)
    qualified = [p for p in found if sum(abs(q["r"] / p["r"] - 1) < 0.12 for q in found) >= 3]
    return qualified, len(found)


def change(first, second):
    """Report coherent width change between different commanded stations.

    A change in diameter can also come from image scaling, seeing or
    nonstellar sources. No direction of motor travel or optical scale
    is inferred here. Refuse ambiguous, weak or insufficient transitions.
    """

    def xy(detections):
        result = []
        for p in detections:
            x, y, hfr = p["x"], p["y"], p["hfr_px"]
            if hfr <= 0 or not np.isfinite([x, y, hfr]).all():
                raise ValueError("Invalid pupil measurement")
            result.append((x, y))
        if len(set(result)) != len(result):
            raise ValueError("Repeated pupil center")
        return result

    pairs = metrics.match_greedy(xy(first), xy(second), [3.0] * len(second))
    shifts = [second[j]["hfr_px"] - first[i]["hfr_px"] for i, j, _ in pairs]
    out = {"shift_px": None, "matches": len(shifts), "agreeing": 0}
    if len(shifts) < 3:
        return dict(out, reason="insufficient_matches")
    middle = float(np.median(shifts))
    out["agreeing"] = int(np.count_nonzero(np.abs(np.asarray(shifts) - middle) <= 0.75))
    if out["agreeing"] < 3 or 4 * out["agreeing"] < 3 * len(shifts):
        return dict(out, reason="inconsistent")
    if abs(middle) < 1.0:
        return dict(out, reason="small_change")
    return dict(out, shift_px=middle, reason=None)
