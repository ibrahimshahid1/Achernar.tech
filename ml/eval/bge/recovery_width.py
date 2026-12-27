"""Offline shared-source width measurement for an already acquired focus grid.

Find stationary, isolated, centrally peaked sources on an aligned stage mean.
For each individual exposure, estimate a common circular Moffat scale by
profiling out a local tilted sky and a nonnegative amplitude per source. No
motor coordinates, names, optical parameters or fit outcomes enter this code.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy import ndimage


# A fixed, conventional heavy-tailed template. The returned HFR is the
# equivalent circular model radius, with no claim of optical calibration.
BETA = 2.5
RADII = np.geomspace(.55, 14., 57)
WINDOW = 14
_Y, _X = np.mgrid[-WINDOW:WINDOW+1, -WINDOW:WINDOW+1]
_DISK = _X**2 + _Y**2 <= WINDOW**2
_RING = _DISK & (_X**2 + _Y**2 >= 10**2)
_CORE = _X**2 + _Y**2 <= 3**2


def _templates(x, y):
    """Integrate each trial profile by two-point Gaussian quadrature per axis."""
    k = (2**(1 / (BETA-1)) - 1) / RADII[:, None]**2
    q = 1 / math.sqrt(12)
    return .25 * sum((1 + k * ((x+u)**2 + (y+v)**2))**(-BETA)
                     for u in (-q, q) for v in (-q, q))


def _noise(stack, valid):
    """Robust estimate of single-frame scatter from neighboring pixel differences."""
    adjacent = valid[:, 1:] & valid[:, :-1]
    if not adjacent.any():
        return 0.
    diff = (stack[:, :, 1:] - stack[:, :, :-1])[:, adjacent]
    return float(np.median(abs(diff)) / (.67448975 * math.sqrt(2)))


def _smooth(image, valid, sigma):
    norm = ndimage.gaussian_filter(valid.astype(float), sigma)
    return ndimage.gaussian_filter(image, sigma) / np.maximum(.05, norm)


def _offset(left, middle, right):
    if middle > left and middle > right:
        return .5 * (left - right) / (left + right - 2 * middle)
    return 0.


def _track(stack, valid, noise, smooth, contrast, y, x, registered):
    """Validate support, persistence and fit residuals before admitting a source."""
    n, height, width = stack.shape
    s = WINDOW
    if y < s or x < s or y+s >= height or x+s >= width:
        return "border"
    region = np.s_[y-s:y+s+1, x-s:x+s+1]
    patch_mask = valid[region]
    if patch_mask[_CORE].mean() < .75 or patch_mask[_DISK].mean() < .85:
        return "mask"
    # Require isolation. Long filaments and close companions continue through
    # this annulus. At a junction the arms can be fainter than the knot, so
    # also check the complete 2D residual against a point-source model below.
    annulus = patch_mask & _RING
    rim = smooth[region][annulus]
    if registered:
        # Test for extended emission after removing an illumination gradient.
        plane = np.column_stack((np.ones(len(rim)), _X[annulus], _Y[annulus]))
        trend = np.linalg.lstsq(plane, rim, rcond=None)[0]
        rim = rim - plane[:, 1:] @ trend[1:]
    level = np.median(rim)
    peak = smooth[y, x] - level
    sigma = noise / (math.sqrt(n) * 2 * math.sqrt(math.pi) * 1.6)
    if peak < 7 * sigma or rim.max() - level > .45 * peak + 4 * sigma:
        return "contaminated"
    dx = _offset(contrast[y, x-1], contrast[y, x], contrast[y, x+1])
    dy = _offset(contrast[y-1, x], contrast[y, x], contrast[y+1, x])
    use = patch_mask & _DISK
    u, v = _X[use] - dx, _Y[use] - dy
    templates = _templates(u, v)
    # Orthogonally project away constant and tilted sky. The dot product
    # against each unit-norm residual template is then the matched-filter
    # signal-to-noise score for the source at this radius.
    plane = np.column_stack((np.ones(len(u)), u, v))
    basis = np.linalg.qr(plane, mode="reduced")[0]
    templates -= (templates @ basis) @ basis.T
    norms = np.linalg.norm(templates, axis=1)
    templates /= norms[:, None]
    patches = stack[:, region[0], region[1]][:, use] / noise
    scores = patches @ templates.T
    mean_scores = scores.mean(0)
    index = int(mean_scores.argmax())
    if index == 0 or index == len(RADII) - 1:
        return "unsupported_template"
    # Both alternating halves of the acquisition must contain the signal.
    for group in (scores[::2], scores[1::2]):
        if group[:, index].mean() * math.sqrt(len(group)) < 5:
            return "not_persistent"
    mean = patches.mean(0)
    residual = mean - basis @ (basis.T @ mean) - mean_scores[index] * templates[index]
    dof = len(mean) - 4
    snr = float(mean_scores[index] * math.sqrt(n))
    # Permit statistical scatter plus moderate seeing and width variation
    # within a stack. A high-SNR junction leaves structured, large residuals.
    chi2 = float(n * (residual @ residual))
    if chi2 > dof + 4 * math.sqrt(2 * dof) + (.20 * snr)**2:
        return "profile_mismatch"
    info = dict(x=float(x + dx), y=float(y + dy), stack_snr=snr,
                stack_hfr_px=float(RADII[index]), reduced_chi2=chi2 / dof)
    if not registered:
        return scores, info

    # Response of the centered, plane-projected template to unit total
    # flux. Hold this calibration fixed across the small jitter stencil.
    gain = norms * (BETA-1) * (2**(1/(BETA-1)) - 1) / (math.pi * RADII**2 * noise)
    stencil = [scores]
    for shift_x, shift_y in ((-.5, 0.), (.5, 0.), (0., -.5), (0., .5)):
        shifted = _templates(u - shift_x, v - shift_y)
        shifted -= (shifted @ basis) @ basis.T
        shifted /= np.linalg.norm(shifted, axis=1)[:, None]
        stencil.append(patches @ shifted.T)
    return (np.stack(stencil, axis=1), gain), info


def _tracks(stack, valid, noise, registered):
    n = len(stack)
    image = stack.mean(axis=0)
    smooth = _smooth(image, valid, 1.6)
    contrast = smooth - _smooth(image, valid, 7.)
    sigma = noise / (math.sqrt(n) * 2 * math.sqrt(math.pi) * 1.6)
    peaks = (contrast > 7 * sigma) & valid & (ndimage.maximum_filter(contrast, 7) == contrast)
    rejected = Counter()
    tracks = []
    for y, x in np.argwhere(peaks):
        outcome = _track(stack, valid, noise, smooth, contrast, y, x, registered)
        if isinstance(outcome, str):
            rejected[outcome] += 1
        else:
            tracks.append(outcome)
    return tracks, dict(rejected)


def _measure(scores, curve):
    # Require actual positive signal at this scale, independently of any
    # gain from the flux prior or common subpixel translation.
    power = np.maximum(scores, 0.)**2
    i = int(curve.argmax())
    support = [int(j) for j in np.flatnonzero(scores[:, i] >= 3.)]
    snr = float(math.sqrt(power[:, i].sum()))
    out = dict(reason=None, star_count=0, hfr=None, support=support, matched_snr=snr)
    if len(support) < 2 or snr < 8.:
        return dict(out, reason="low_support")
    if i == 0 or i == len(RADII) - 1:
        return dict(out, reason="unsupported_width")
    delta = _offset(curve[i-1], curve[i], curve[i+1])
    radius = float(RADII[i] * (RADII[1] / RADII[0])**delta)
    return dict(out, star_count=len(support), hfr=radius)


def _flux_prior(scores, gain):
    """Inverse-variance flux estimate for each track from the other frames.

    The preliminary common scale maximizes the independent-amplitude fit.
    Treat changes in transparency or profile mismatch as 10% fractional
    scatter in addition to the uncertainty of the flux estimate.
    """
    index = (np.maximum(scores, 0.)**2).sum(axis=1).argmax(axis=1)
    peak = scores[np.arange(len(scores)), :, index]
    response = gain[:, index].T
    observation = peak * response
    weight = response**2
    other_weight = weight.sum(axis=0) - weight
    mean = np.maximum((observation.sum(axis=0) - observation) / other_weight, 0.)
    variance = 1 / other_weight + (.1 * mean)**2
    return mean[:, :, None], 1 / variance[:, :, None]


def _registered_curves(stencil, gain):
    """Profile out flux and a bounded translation shared by all stars.

    Axes are frame, source, centroid stencil and trial radius. For each
    radius we maximize the regularized Gaussian likelihood over nonnegative
    source fluxes. Quadratic interpolation of the summed likelihood along
    each axis approximates the gain from one common pointing correction.
    """
    scores = stencil[:, :, 0, :]
    mean, precision = _flux_prior(scores, gain)

    def profile(raw):
        numerator = np.maximum(raw * gain + precision * mean, 0.)
        return (numerator**2 / (gain**2 + precision) - precision * mean**2).sum(axis=1)

    center, left, right, down, up = [profile(stencil[:, :, i, :]) for i in range(5)]
    curve = center.copy()
    for below, above in ((left, right), (down, up)):
        slope = above - below
        curvature = 4 * (2 * center - below - above)
        shift = np.clip(slope / np.maximum(curvature, 1e-6), -.75, .75)
        curve += np.maximum(0., shift * slope - .5 * curvature * shift**2)
    return scores, curve


def measure_stage(images, masks, *, registered=False):
    """Measure the complete image group using only this stage's exposures.

    Inputs are a chronological stack and one mapping of exclusion masks per
    exposure. Nonzero mask entries (including saturation) and nonfinite pixels
    are excluded throughout the stack. Small pointing jitter is tolerated,
    but a registered and uncrowded stellar field is assumed. Each individual
    frame retains its own width and can independently fail support. The
    optional registered arm removes a tilted annulus background, borrows
    flux information across exposures, and profiles out small translations.
    Within-stage widths are correlated. No other stage contributes.
    """
    stack = np.array(images, dtype=float, copy=True)
    if stack.ndim != 3 or len(stack) < 2 or min(stack.shape[1:]) < 2*WINDOW + 1:
        raise ValueError("Expected at least two equal images with enough spatial support")
    if len(masks) != len(stack):
        raise ValueError("Expected one mask mapping per image")
    valid = np.isfinite(stack).all(axis=0)
    for mapping in masks:
        for mask in mapping.values():
            if np.shape(mask) != valid.shape:
                raise ValueError("Exclusion mask shape differs from image")
            valid &= np.asarray(mask) == 0
    stack[:, ~valid] = 0.
    noise = _noise(stack, valid)
    tracks, rejected = _tracks(stack, valid, noise, registered) if noise > 0 else ([], {})
    if len(tracks) >= 2:
        if registered:
            stencil = np.stack([s[0] for s, _ in tracks], axis=1)
            gain = np.stack([s[1] for s, _ in tracks])
            scores, curves = _registered_curves(stencil, gain)
        else:
            scores = np.stack([s for s, _ in tracks], axis=1)
            curves = (np.maximum(scores, 0.)**2).sum(axis=1)
        frames = [_measure(row, curve) for row, curve in zip(scores, curves, strict=True)]
    else:
        reason = "few_tracks" if noise > 0 else "invalid_noise"
        frames = [dict(reason=reason, star_count=0, hfr=None, support=[]) for _ in stack]
    return dict(tracks=[track for _, track in tracks], rejected=rejected, noise=noise,
                valid_pixels=int(valid.sum()), frames=frames)
