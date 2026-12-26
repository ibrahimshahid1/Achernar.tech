"""Offline paired half-flux-radius experiment on fixed synthetic crops.

No candidate detection, gate, sky estimation or label generation runs here.
The whole-pixel calculation is the unchanged focus reference. Only aperture
photometry differs in the fractional arm. See the BGE README for the targets.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, optimize, special

from ml.labels import psf_measure as psf
from .scenarios import Stamp, circle_pixel_overlap, numerical_hfr


RADIUS_TOL = 1e-7


class _SignedDisk:
    """Exact circle/square areas for a signed, piecewise constant image."""

    def __init__(self, residual, cx, cy):
        y, x = np.indices(residual.shape)
        self.x = x.ravel() - cx
        self.y = y.ravel() - cy
        ax, ay = np.abs(self.x), np.abs(self.y)
        self.near = np.hypot(np.maximum(ax - .5, 0), np.maximum(ay - .5, 0))
        self.far = np.hypot(ax + .5, ay + .5)
        order = self.far.argsort()
        self.edges = self.far[order]
        flux = np.asarray(residual, dtype=np.float64).ravel()
        self.parts = np.stack((np.maximum(flux, 0), np.maximum(-flux, 0)))
        self.prefix = np.pad(self.parts[:, order].cumsum(axis=1), ((0, 0), (1, 0)))

    def flux_parts(self, radius):
        full = self.prefix[:, np.searchsorted(self.edges, radius, side="right")]
        cut = (self.near < radius) & (self.far > radius)
        if not cut.any():
            return full
        x, y = self.x[cut], self.y[cut]
        area = circle_pixel_overlap(x - .5, x + .5, y - .5, y + .5, radius)
        return full + self.parts[:, cut] @ np.clip(area, 0, 1)

    def half(self, aperture):
        """Search in radial order, even when signed flux crosses half repeatedly.

        P and N are monotone accumulated positive and negative magnitudes.
        P(right) - N(left) bounds the signed flux everywhere in an interval.
        This permits pruning without assuming a monotone signed curve. Crossings
        narrower than the final radial tolerance may be unresolved.
        """
        p, n = self.flux_parts(aperture)
        total = float(p - n)
        if total <= 0:
            return None
        half = .5 * total
        stack = [(0., aperture, 0., p, n)]
        while stack:
            lo, hi, n_lo, p_hi, n_hi = stack.pop()
            if p_hi - n_lo < half:
                continue
            if hi - lo <= RADIUS_TOL:
                if p_hi - n_hi >= half:
                    return hi, total
                continue
            mid = .5 * (lo + hi)
            p_mid, n_mid = self.flux_parts(mid)
            if p_mid - n_mid < half:
                stack.append((mid, hi, n_mid, p_hi, n_hi))
            stack.append((lo, mid, n_lo, p_mid, n_mid))
        return None


def _measurement(reason=None):
    return dict(hfr_px=None, reason=reason, first_hfr_px=None, first_flux=None,
                aperture_px=None, aperture_flux=None, clipped=None)


def _two_pass(half, radii, cap, available_radius):
    result = _measurement()
    aperture = min(20., cap)
    for stage in ("first", "second"):
        if np.searchsorted(radii, aperture, side="right") < 4:
            result["reason"] = f"{stage}_insufficient_pixels"
            break
        measured = half(aperture)
        if measured is None:
            result["reason"] = f"{stage}_nonpositive_flux"
            break
        radius, flux = measured
        if stage == "first":
            aperture = min(max(4 * radius, 6.), cap)
            result.update(first_hfr_px=radius, first_flux=flux, aperture_px=aperture,
                          clipped=bool(aperture > available_radius))
        else:
            result.update(hfr_px=radius, aperture_flux=flux)
            if radius <= 0:
                result["reason"] = "nonpositive_radius"
    return result


def paired_hfr(crop, level, sigma, *, fixed_aperture_check=False):
    """Measure the same crop twice, with one 3σ-core centroid and signed residual.

    Use scalar sky and noise together or two per-pixel maps. Masked, saturated
    and edge-truncated detections must already have been excluded by the caller.
    Invalid arrays fail both arms. Preserve a returned zero radius in diagnostics
    but mark it unusable, as in the existing focus acceptance path.
    """
    out = dict(center_xy=None, core_flux=None, first_aperture_px=None)
    if fixed_aperture_check:
        out["fractional_at_whole_aperture_px"] = None

    def refused(reason):
        return dict(out, whole=_measurement(reason), fractional=_measurement(reason))

    image = np.asarray(crop, dtype=np.float32)
    if image.ndim != 2 or image.size == 0:
        return refused("invalid_geometry")
    if not np.isfinite(image).all():
        return refused("nonfinite_crop")
    if np.ndim(level) == np.ndim(sigma) == 0:
        sky, noise = float(level), max(float(sigma), 1e-6)
    else:
        sky = np.asarray(level, dtype=np.float32).astype(np.float64)
        noise = np.asarray(sigma, dtype=np.float32).astype(np.float64)
        if sky.shape != image.shape or noise.shape != image.shape:
            return refused("invalid_geometry")
    if not (np.isfinite(sky).all() and np.isfinite(noise).all() and np.all(noise > 0)):
        return refused("invalid_sky_or_noise")
    residual = image.astype(np.float64) - sky
    core = np.maximum(residual - 3. * noise, 0.)
    flux = psf._f64_sum(core)
    out["core_flux"] = flux
    if flux <= np.finfo(float).eps:
        return refused("no_positive_core")
    y, x = np.indices(core.shape)
    cx, cy = psf._f64_sum(x * core) / flux, psf._f64_sum(y * core) / flux
    h, w = image.shape
    cap = min(w, h) / 2. - 1.
    available = min(cx + .5, cy + .5, w - .5 - cx, h - .5 - cy)
    out.update(center_xy=[cx, cy], first_aperture_px=min(cap, 20.))
    radii = np.sqrt((x - cx)**2 + (y - cy)**2).ravel()
    order = radii.argsort(kind="stable")
    radii, values = radii[order], residual.ravel()[order]

    def whole(aperture):
        return psf._cog_half_radius_rust(radii, values, aperture)

    disk = _SignedDisk(residual, cx, cy)
    out["whole"] = _two_pass(whole, radii, cap, available)
    out["fractional"] = _two_pass(disk.half, radii, cap, available)
    if fixed_aperture_check and out["whole"]["reason"] is None:
        # Isolate the second pass from changes in first-pass radius.
        aperture = out["whole"]["aperture_px"]
        if aperture == out["fractional"]["aperture_px"]:
            out["fractional_at_whole_aperture_px"] = out["fractional"]["hfr_px"]
        else:
            fixed = disk.half(aperture)
            if fixed is not None:
                out["fractional_at_whole_aperture_px"] = fixed[0]
    return out


def fractional_cog_hfr(crop, level, noise):
    """Fractional arm convenience wrapper, returning None on refusal."""
    arm = paired_hfr(crop, level, noise)["fractional"]
    return arm["hfr_px"] if arm["reason"] is None else None


@dataclass(frozen=True)
class Profile:
    name: str
    family: str
    fwhm_px: float = 0.0  # Major axis for ellipses. Core for the asymmetric mixture.
    axis_ratio: float = 1.0
    angle_deg: float = 0.0
    beta: float = 0.0
    outer_radius_px: float = 0.0
    obstruction: float = 0.0
    vane_px: float = 0.0
    seeing_sigma_px: float = 0.0

    @property
    def side(self):
        return (int(min(128, 4 * self.outer_radius_px + 16))
                if self.family == "pupil" else 32)


PROFILES = (
    Profile("gaussian_undersampled", "gaussian", 1.55),
    Profile("gaussian_compact", "gaussian", 2.5),
    Profile("gaussian_broad", "gaussian", 5.5),
    Profile("gaussian_oval_0", "gaussian", 4., .6),
    Profile("gaussian_oval_33", "gaussian", 4., .6, 33.),
    Profile("moffat_steep", "moffat", 2.3, beta=5.),
    Profile("moffat_compact", "moffat", 3.2, beta=2.8),
    Profile("moffat_wings", "moffat", 5.2, beta=2.25),
    Profile("moffat_oval_0", "moffat", 4.2, .65, 0., 3.5),
    Profile("moffat_oval_72", "moffat", 4.2, .65, 72., 3.5),
    Profile("asymmetric_tail", "mixture", 2.8, angle_deg=30.),
    Profile("donut_12", "pupil", outer_radius_px=12, obstruction=.30, seeing_sigma_px=1.),
    Profile("donut_21", "pupil", outer_radius_px=21, obstruction=.36, seeing_sigma_px=1.4),
    Profile("spider_31", "pupil", outer_radius_px=31, obstruction=.33, seeing_sigma_px=1.25,
            vane_px=.9, angle_deg=25.),
    Profile("large_hole_31", "pupil", outer_radius_px=31, obstruction=.68, seeing_sigma_px=1.1),
)
# Full Cartesian cell in quarter-pixel steps, including the centered and tied cases.
PHASES = tuple((x, y) for x in (-.5, -.25, 0., .25) for y in (-.5, -.25, 0., .25))


def _scale(p):
    if p.family == "moffat":
        return p.fwhm_px / (2 * math.sqrt(2**(1 / p.beta) - 1))
    return p.fwhm_px / math.sqrt(8 * math.log(2))


def _mixture(p):
    # A coma-like asymmetry stress, not a physical wavefront model.
    # The weighted displacement from the specified photocenter is zero.
    s = _scale(p)
    return ((.8, -.5 * s, s), (.2, 2 * s, 1.8 * s))


def _pupil_span(p, radius):
    # Four radial vanes of constant width cut out sectors on each ring.
    return np.pi / 2 - 2 * np.arcsin(.5 * p.vane_px / radius)


def _rice_cdf(radius, displacement, sigma):
    # Circular aperture probability for a displaced isotropic Gaussian.
    return special.chndtr((radius / sigma)**2, 2., (displacement / sigma)**2)


def optical_fraction(p, radius):
    """Continuous fraction of total light about the noiseless photocenter.

    This target never uses the pixel aperture estimator. Stretching one
    coordinate of an axisymmetric source leaves the original polar angle
    uniform. For blurred pupil rings, integrate the displaced Gaussian disk
    probabilities over physical pupil radius, weighted by open arc length.
    """
    if p.family == "mixture":
        return sum(w * _rice_cdf(radius, d, s) for w, d, s in _mixture(p))
    if p.family == "pupil":
        lo, hi = p.obstruction * p.outer_radius_px, p.outer_radius_px

        def arc(t):
            return t * _pupil_span(p, t)

        weight = integrate.quad(arc, lo, hi)[0]
        return integrate.quad(lambda t: arc(t) * _rice_cdf(radius, t, p.seeing_sigma_px),
                              lo, hi, epsabs=1e-9)[0] / weight

    def circular(r):
        z = (r / _scale(p))**2
        if p.family == "gaussian":
            return -math.expm1(-.5 * z)
        return 1 - (1 + z)**(1 - p.beta)

    if p.axis_ratio == 1:
        return circular(radius)

    def at_angle(theta):
        factor = math.hypot(math.cos(theta), p.axis_ratio * math.sin(theta))
        return circular(radius / factor)

    return 2 / np.pi * integrate.quad(at_angle, 0., np.pi / 2)[0]


def optical_hfr(p, aperture=None):
    """Half of infinite total flux, or half within a supplied true-center disk."""
    target = .5 if aperture is None else .5 * optical_fraction(p, aperture)
    upper = p.side if aperture is None else aperture
    return optimize.brentq(lambda r: optical_fraction(p, r) - target, 0., upper)


def _normal_bins(n, mu, sigma):
    return np.diff(special.ndtr((np.arange(n + 1) - .5 - mu) / sigma), axis=-1)


def _blurred_pupil(p, cx, cy, order):
    # Integrate in polar coordinates before seeing. For each infinitesimal
    # pupil element the detector integral of the Gaussian PSF is separable.
    radius, weights = np.polynomial.legendre.leggauss(6 * order)
    lo, hi = p.obstruction * p.outer_radius_px, p.outer_radius_px
    radius = lo + .5 * (radius + 1) * (hi - lo)
    span = _pupil_span(p, radius)
    weights *= radius * span
    n = 10 * order
    phase, angular_weights = np.polynomial.legendre.leggauss(n)
    phase *= .5
    packets = (radius.size, 4, n)
    theta = (np.deg2rad(p.angle_deg) + (np.arange(4)[None, :, None] + .5) * np.pi / 2
             + span[:, None, None] * phase)
    weights = np.broadcast_to(weights[:, None, None] * angular_weights, packets).reshape(-1, 1)
    dx = (radius[:, None, None] * np.cos(theta)).reshape(-1, 1)
    dy = (radius[:, None, None] * np.sin(theta)).reshape(-1, 1)
    gx = _normal_bins(p.side, cx + dx, p.seeing_sigma_px)
    gy = _normal_bins(p.side, cy + dy, p.seeing_sigma_px)
    return gy.T @ (gx * (weights / weights.sum()))


def render(p, cx, cy, order=8):
    """Expected pixel-integrated signal for unit incident flux, without crop renormalization."""
    n = p.side
    angle = math.radians(p.angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    if p.family == "pupil":
        return _blurred_pupil(p, cx, cy, order)
    if p.family == "mixture":
        return sum(w * np.outer(_normal_bins(n, cy + d * s, sig), _normal_bins(n, cx + d * c, sig))
                   for w, d, sig in _mixture(p))
    scale = _scale(p)
    if p.family == "gaussian" and (p.axis_ratio == 1 or p.angle_deg == 0):
        return np.outer(_normal_bins(n, cy, scale * p.axis_ratio), _normal_bins(n, cx, scale))
    # Tensor-product Gauss–Legendre quadrature over each unit square.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    centers = np.arange(n)[:, None] + .5 * nodes
    x, y = centers.ravel()[None, :] - cx, centers.ravel()[:, None] - cy
    z = ((c*x + s*y)**2 + ((-s*x + c*y) / p.axis_ratio)**2) / scale**2
    density = (.5 * np.exp(-.5*z) if p.family == "gaussian"
               else (p.beta - 1) * (1 + z)**-p.beta) / (np.pi * scale**2 * p.axis_ratio)
    return .25 * np.einsum("ijkl,j,l->ik", density.reshape(n, order, n, order), weights, weights)


ARMS = ("whole", "fractional")
SEED = 802812
READ_SIGMA = 6.


def _trial(p, phase, source, optical, sampled, condition, draw, flux, noise, threshold):
    signal = flux * source
    yy, xx = np.indices(source.shape)
    sky = (930. + .1*xx - .15*yy).astype(np.float32)
    sigma = np.full_like(sky, threshold)
    image = (sky + signal + noise).astype(np.float32)
    result = paired_hfr(image, sky, sigma, fixed_aperture_check=True)
    historic = psf.rust_compute_hfr_with_sky(image, level=sky, sigma=sigma)
    # Deliberately require identical whole-pixel calculations for every trial.
    stored = result["whole"]["hfr_px"]
    if not ((stored is None and np.isnan(historic)) or stored == historic):
        raise AssertionError((p.name, phase, condition, draw, stored, historic))

    identifier = f"{p.name}-{phase}-{condition}-{draw}"
    dx, dy = PHASES[phase]
    center = result["center_xy"]
    row = dict(id=identifier, profile=p.name, family=p.family, phase_xy_px=[dx, dy],
               condition=condition, draw=draw, flux_adu=flux, core_sigma_adu=threshold,
               expected_peak_snr=float(signal.max() / READ_SIGMA),
               crop_fraction=float(source.sum()), optical_hfr_px=optical,
               sampled_hfr_px=sampled, **result)
    if center is not None:
        row["center_error_px"] = math.dist(center, (p.side/2 + dx, p.side/2 + dy))
        row["optical_fraction_at_first_aperture"] = optical_fraction(p, result["first_aperture_px"])
    for key in ARMS:
        arm = row[key]
        if arm["reason"] is not None:
            continue
        radius = arm["hfr_px"]
        aperture = arm["aperture_px"]
        # Diagnostic only. Each arm may choose a different second aperture.
        # Keep the two primary comparison targets common to the pair.
        arm["optical_error"] = radius / optical - 1
        arm["sampled_error"] = radius / sampled - 1
        arm["optical_fraction_at_aperture"] = optical_fraction(p, aperture)
        arm["optical_hfr_at_aperture_px"] = optical_hfr(p, aperture)
    return row


def trials(profiles=PROFILES, phases=range(len(PHASES)), draws=3, seed=SEED):
    """Known sky and one fixed source per crop. No selection by measured SNR.

    Each noise draw is shared across all phases and both flux levels within
    a shape. The phase sweep is a repeated measure, not independent sampling.
    """
    for p in profiles:
        optical = optical_hfr(p)
        # Bright pupils have comparable surface brightness over the open disk.
        bright = (130 * np.pi * p.outer_radius_px**2 * (1 - p.obstruction**2)
                  if p.family == "pupil" else 4500.)
        # Fix total weak flux once per profile, never rescale per phase.
        weak = 3.5 * READ_SIGMA / render(p, p.side/2, p.side/2).max()
        rng = np.random.default_rng(np.random.SeedSequence([seed, *p.name.encode()]))
        noise = rng.normal(0., READ_SIGMA, size=(draws, p.side, p.side))
        for phase in phases:
            dx, dy = PHASES[phase]
            cx, cy = p.side/2 + dx, p.side/2 + dy
            source = render(p, cx, cy)
            # The BGE convention uses uniform light within each pixel. Its
            # overlap calculation is shared with the candidate, so always
            # score against independent continuous truth as well.
            stamp = Stamp(source, 0, 0, p.side/2 - 1)
            sampled, _ = numerical_hfr(stamp, cx, cy)
            args = p, phase, source, optical, sampled
            yield _trial(*args, "ideal", 0, bright, 0., 1e-6)
            yield _trial(*args, "core_threshold", 0, bright, 0., READ_SIGMA)
            for draw, field in enumerate(noise):
                yield _trial(*args, "read", draw, bright, field, READ_SIGMA)
                yield _trial(*args, "weak", draw, weak, field, READ_SIGMA)


def _errors(errors):
    if len(errors) == 0:
        return None
    absolute = np.abs(errors)
    return dict(signed_median=float(np.median(errors)), median_absolute=float(np.median(absolute)),
                p90_absolute=float(np.quantile(absolute, .90)), p95_absolute=float(np.quantile(absolute, .95)),
                max_absolute=float(absolute.max()), within_10pct=int((absolute < .1).sum()))


def _phase_spans(rows, pairs):
    # Use only *complete* phase sweeps in both arms. A few surviving phases
    # can mask large jumps when either arm fails elsewhere in the cell.
    def sweep(r):
        return r["profile"], r["condition"], r["draw"]

    groups = {}
    for row in pairs:
        groups.setdefault(sweep(row), []).append(row)
    complete = [group for group in groups.values()
                if {tuple(r["phase_xy_px"]) for r in group} == set(PHASES)]
    spans = {k: [float(np.ptp([r[k]["hfr_px"] for r in group])) for group in complete]
             for k in ARMS}
    return dict(attempted=len({sweep(r) for r in rows}), complete=len(complete),
                smaller_fractional_span=sum(f < w for w, f in zip(spans["whole"], spans["fractional"])),
                median_span_px={k: float(np.median(v)) if v else None for k, v in spans.items()})


def summarize(rows):
    """Preserve every attempted case. Quantiles and transitions use valid pairs."""
    valid = {key: [r for r in rows if r[key]["reason"] is None] for key in ARMS}
    pairs = [r for r in rows if all(r[k]["reason"] is None for k in ARMS)]
    out = dict(attempted=len(rows), paired=len(pairs), phase_sweeps=_phase_spans(rows, pairs),
               both_invalid=len(rows) - sum(map(len, valid.values())) + len(pairs))
    fixed = [r for r in pairs if r["fractional_at_whole_aperture_px"] is not None]
    out["fixed_second_aperture"] = dict(
        paired=len(fixed),
        whole=_errors([r["whole"]["optical_error"] for r in fixed]),
        fractional=_errors([r["fractional_at_whole_aperture_px"] / r["optical_hfr_px"] - 1
                            for r in fixed]),
    )
    for key in ARMS:
        out[key] = dict(valid=len(valid[key]), only=len(valid[key]) - len(pairs),
                        refused=dict(Counter(r[key]["reason"] for r in rows if r[key]["reason"])),
                        clipped=sum(bool(r[key]["clipped"]) for r in valid[key]),
                        aperture_truncation=_errors([r[key]["optical_hfr_at_aperture_px"]
                                                     / r["optical_hfr_px"] - 1 for r in pairs]),
                        optical_all_valid=_errors([r[key]["optical_error"] for r in valid[key]]))
    for target in ("optical", "sampled"):
        errors = {k: np.array([r[k][target + "_error"] for r in pairs]) for k in ARMS}
        before, after = [np.abs(errors[k]) for k in ARMS]
        delta = after - before
        summary = {k: _errors(errors[k]) for k in ARMS}
        summary.update(gained_10pct=int(((before >= .1) & (after < .1)).sum()),
                       lost_10pct=int(((before < .1) & (after >= .1)).sum()),
                       improved=int((delta < -1e-6).sum()), worsened=int((delta > 1e-6).sum()),
                       tied=int((np.abs(delta) <= 1e-6).sum()),
                       median_absolute_error_change=float(np.median(delta)) if pairs else None,
                       worst_regressions=[pairs[i]["id"] for i in np.argsort(-delta)[:3] if delta[i] > 1e-6])
        out[target] = summary
    return out


def run(out, seed=SEED, draws=3):
    if draws < 1:
        raise ValueError("at least one noise draw required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = list(trials(seed=seed, draws=draws))
    conditions = ("ideal", "core_threshold", "read", "weak")
    report = dict(
        schema="aperture-shapes-dev-1", seed=seed, noise_draws=draws,
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        profiles=[asdict(p) for p in PROFILES], phases_xy_px=PHASES,
        read_sigma_adu=READ_SIGMA, radial_tolerance_px=RADIUS_TOL,
        design="Fixed known-sky crops, same read draws across phases and flux levels per profile.",
        targets={"optical": "Full continuous profile about noiseless photocenter",
                 "sampled": "Uniform-pixel noiseless truth inside crop cap, shared geometry with fractional arm"},
        attempted=len(rows), historical_reference_agreements=len(rows),
        by_condition={}, by_profile={},
    )
    for condition in conditions:
        group = [r for r in rows if r["condition"] == condition]
        report["by_condition"][condition] = summarize(group)
        report["by_profile"][condition] = {
            p.name: summarize([r for r in group if r["profile"] == p.name]) for p in PROFILES
        }
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    with (out / "trials.jsonl").open("w") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh development output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    report = run(args.out, args.seed, args.draws)
    for condition, group in report["by_condition"].items():
        print(condition, group["paired"], "/", group["attempted"], "paired",
              "optical within 10%", *(group["optical"][k]["within_10pct"] for k in ARMS))


if __name__ == "__main__":
    main()
