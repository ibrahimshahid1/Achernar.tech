"""Offline measurement of overlapping hollow pupils from coherent radial edges.

Use gradients to propose centers and jointly estimate radial light profiles.
These are shape hypotheses. Three unrelated shells can mimic the field.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

ANGLE = np.arange(64) * (2 * np.pi / 64)
C, S = np.cos(ANGLE), np.sin(ANGLE)
DESIGN = np.column_stack([np.ones_like(C), C, S])


def _votes(z, bad, noise):
    """Cast each significant gradient inward. A center is a local maximum
    over directions. Nearby radii can vote for the same rim.
    """
    dy, dx = np.gradient(ndimage.gaussian_filter(z, 1.1))
    mag = np.hypot(dx, dy)
    valid = mag > 0.70 * noise
    if bad.any():
        valid &= ~ndimage.maximum_filter(bad, 13)
    y, x = np.nonzero(valid)
    if len(x) < 70:
        return []
    u, v = dx[y, x] / mag[y, x], dy[y, x] / mag[y, x]
    h, w = (np.array(z.shape) + 1) // 2
    choices = []
    for r in range(16, 53, 2):
        cy = np.rint((y + r * v) / 2).astype(int)
        cx = np.rint((x + r * u) / 2).astype(int)
        ok = (cy >= 0) & (cx >= 0) & (cx < w) & (cy < h)
        raw = np.bincount(cy[ok] * w + cx[ok], minlength=h * w).reshape(h, w)
        grid = ndimage.uniform_filter(raw.astype(np.float32), 3, mode="constant") * 9
        ii, jj = np.nonzero((grid > max(26, 1.4 * r)) & (grid == ndimage.maximum_filter(grid, 5)))
        choices.extend(zip((grid[ii, jj] / r).tolist(), (2 * jj).tolist(), (2 * ii).tolist(), [r] * len(jj)))
    proposed = []
    for _strength, x, y, r in sorted(choices, reverse=True):
        if all((x - a) ** 2 + (y - b) ** 2 >= (0.34 * max(r, c)) ** 2 for a, b, c in proposed):
            proposed.append((x, y, r))
            if len(proposed) == 96:
                break
    return proposed


def _fit(image, bad, noise, x, y, r):
    def rays(radii):
        a = x + radii[:, None] * C
        b = y + radii[:, None] * S
        if min(a.min(), b.min(), image.shape[1] - 1 - a.max(), image.shape[0] - 1 - b.max()) < 1:
            return
        if ndimage.map_coordinates(bad, [b, a], order=1, output=np.float32, prefilter=False).any():
            return
        return ndimage.map_coordinates(image, [b, a], order=1, prefilter=False)

    # Recenter on the first harmonic of the radial derivative peaks.
    # A different ring can have a stronger edge in some directions.
    x0, y0, r0 = x, y, r
    for i in range(2):
        width = max(6, 0.24 * r) if not i else max(5, 0.15 * r)
        grid = np.arange(-width, width + 0.25, 0.5) + r
        levels = rays(grid)
        if levels is None:
            return
        grad = -ndimage.gaussian_filter1d(levels, 2.5, axis=0, order=1) * 2
        peaks = np.argmax(grad, axis=0)
        ok = (peaks >= 3) & (peaks < len(grid) - 3) & (grad.max(0) > 0.50 * noise)
        edges = grid[peaks]
        if ok.sum() < 39:
            return
        for cutoff in (3.0, 2.0, 1.6):
            fit = np.linalg.lstsq(DESIGN[ok], edges[ok], rcond=None)[0]
            ok &= abs(edges - DESIGN @ fit) < cutoff
            if ok.sum() < (39 if not i else 43):
                return
        r = float(fit[0])
        x += float(fit[1])
        y += float(fit[2])
        if abs(r - r0) > 4 or np.hypot(x - x0, y - y0) > 5 or not 15 <= r <= 52:
            return
    return x, y, r, int(ok.sum())


def _profiles(z, bad, noise, group):
    # Simultaneously estimate the level in each one-pixel radial bin
    # of each rim plus a shared local sky. Each pixel belongs to at most
    # one bin per star. Accumulate normal equations without a dense design.
    x, y, r, _ = np.transpose(group)
    lo = np.floor([min(y - 1.38 * r), min(x - 1.38 * r)]).astype(int)
    hi = np.ceil([max(y + 1.38 * r), max(x + 1.38 * r)]).astype(int) + 1
    if min(lo) < 0 or max(hi - z.shape) > 0:
        return []
    cut = np.s_[lo[0] : hi[0], lo[1] : hi[1]]
    yy, xx = np.mgrid[cut]
    dist = np.hypot(xx[..., None] - x, yy[..., None] - y)
    within = (dist < 1.38 * r).any(axis=-1)
    if bad[cut][within].any():
        return []
    obs = z[cut][within].astype(float)
    counts = np.ceil(1.2 * r).astype(int)
    split = np.cumsum(np.r_[0, counts])
    bins = np.floor(dist[within]).astype(int)
    bins = np.where(bins < counts, bins + split[:-1], split[-1])
    sky = np.column_stack(
        [np.ones_like(obs), (xx[within] - np.mean(x)) / max(r), (yy[within] - np.mean(y)) / max(r)]
    )
    if len(obs) < 5 * split[-1]:
        return []
    # k is also the sentinel for all pixels beyond a profile.
    k = int(split[-1])
    weights = np.ones_like(obs)
    # Limit the leverage of spider vanes, hot pixels and asymmetric arcs.
    for _ in range(3):
        rhs = np.zeros(k + 3)
        matrix = np.zeros((k + 3, k + 3))
        matrix[k:, k:] = sky.T @ (weights[:, None] * sky)
        rhs[k:] = sky.T @ (obs * weights)
        for b in bins.T:
            rhs[:k] += np.bincount(b, weights * obs, minlength=k + 1)[:k]
            for j in range(3):
                matrix[k + j, :k] += np.bincount(b, weights * sky[:, j], minlength=k + 1)[:k]
            for c in bins.T:
                matrix[:k, :k] += np.bincount(b * (k + 1) + c, weights, minlength=(k + 1) ** 2).reshape(
                    k + 1, k + 1
                )[:k, :k]
        matrix[:k, k:] = matrix[k:, :k].T
        try:
            solution = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return []
        resid = obs - sky @ solution[k:] - np.r_[solution[:k], 0][bins].sum(axis=1)
        weights = np.minimum(1.0, 2.5 * noise / np.maximum(abs(resid), 1e-8))
    if not np.isfinite(solution).all() or np.median(abs(resid)) > 2.25 * noise:
        return []
    result = []
    for i, (u, v, radius, sectors) in enumerate(group):
        p = solution[split[i] : split[i + 1]]
        grid = np.arange(len(p)) + 0.5
        inner = np.median(p[grid < 0.12 * radius])
        crest = np.median(p[(grid > 0.53 * radius) & (grid < 0.79 * radius)])
        if min(crest, crest - inner) < 3 * noise or abs(inner) > max(3 * noise, 0.5 * crest):
            continue
        if abs(np.median(p[grid > 1.12 * radius])) > max(2 * noise, 0.3 * crest):
            continue
        # Signed flux, with the area of a bin proportional to its midpoint.
        f = np.cumsum(grid * p)
        if f[-1] <= 0:
            continue
        j = int(np.argmax(f >= 0.5 * f[-1]))
        if not 0 < j < len(f):
            continue
        hfr = float(j + (0.5 * f[-1] - f[j - 1]) / (f[j] - f[j - 1]))
        if not 0.62 * radius <= hfr <= 0.88 * radius:
            continue
        result.append(
            dict(x=u, y=v, r=radius, hfr_px=hfr, sectors=sectors, snr=float(crest / noise), group=len(group))
        )
    return result


def _groups(hits):
    """Require shared radius support before linking intersecting profiles.

    For instance an intersection can also suggest a smaller, false circle.
    Skip chains and triples rather than treating parts as isolated pairs.
    """
    rest = [p for p in hits if sum(abs(q[2] / p[2] - 1) < 0.12 for q in hits) >= 3]
    while rest:
        group = [rest.pop()]
        for x, y, r, _ in group:
            for p in rest[:]:
                if np.hypot(p[0] - x, p[1] - y) <= 1.27 * (r + p[2]):
                    group.append(p)
                    rest.remove(p)
        if len(group) <= 2:
            yield group


def detect(image, bad):
    """Estimate shapes from an image with a supplied exclusion mask.

    Apply the same local noise estimator as pupil_search. The second
    output counts measurements before testing final scale agreement.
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
    for x, y, r in _votes(np.clip(z, -40 * noise, 60 * noise), invalid, noise):
        p = _fit(z, invalid, noise, x, y, r)
        if p is not None and all(np.hypot(p[0] - q[0], p[1] - q[1]) >= 0.32 * max(p[2], q[2]) for q in found):
            found.append(p)
    found = [p for group in _groups(found) for p in _profiles(z, invalid, noise, group)]
    qualified = [p for p in found if sum(abs(q["r"] / p["r"] - 1) < 0.12 for q in found) >= 3]
    return qualified, len(found)
