"""Reduce fixed independent reference stars in saved, linear mono exposures."""

from __future__ import annotations

import argparse
import hashlib
import io
from importlib.metadata import PackageNotFoundError, version
import json
import math
import sys
from pathlib import Path

import numpy as np


SCHEMA = "achernar-focuser-stars-v2"
LIMIT_KEYS = ("SATURATE", "LINMAX0", "LINMAX1", "LINMAX2", "LINMAX3")
CAPTURE_KEYS = ("INSTRUME", "EXPTIME", "ISOSPEED", "GAIN", "DATE-OBS", "XBINNING", "YBINNING", "FOCPOS", "FILTER",
                "TIMESYS", "BAYERPAT", "XBAYROFF", "YBAYROFF", *LIMIT_KEYS)
RECIPE = {
    "schema": SCHEMA, "source": None, "linear_mono_adu": False, "cfa_sample": None,
    "gain_e_per_adu": None, "saturation_adu": None,
    "aperture_radius_px": None, "annulus_inner_px": None, "annulus_outer_px": None,
    "min_snr": 50, "max_centroid_shift_px": 1.0,
    "stars": [{"id": None, "x": None, "y": None}],
    "frames": [{"frame": None, "file": None, "bad_mask": None, "dx": 0, "dy": 0}],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name):
    require(type(value) in (float, int) and abs(value) <= 1e12, f"{name}: expected a finite number")
    return float(value)


def select_plane(image, header, sample, mask):
    """Select one unchanged sublattice of an unbinned Achernar Bayer FITS."""
    pattern = str(header.get("BAYERPAT", "")).strip().upper()
    if sample is None:
        require(not pattern, "Bayer mosaic requires an explicit cfa_sample")
        return image
    require(isinstance(sample, dict) and set(sample) == {"pattern", "x", "y"},
            "cfa_sample needs pattern, x and y")
    expected, x, y = (sample[k] for k in ("pattern", "x", "y"))
    require(expected in ("RGGB", "GRBG", "GBRG", "BGGR") and type(x) is type(y) is int
            and x in (0, 1) and y in (0, 1), "invalid cfa_sample")
    require((mask and not pattern) or pattern == expected, "FITS BAYERPAT differs from cfa_sample")
    require(all(header.get(axis+"BAYROFF", 0) == 0 and header.get(axis+"BINNING", 1) == 1
                for axis in ("X", "Y")), "unsupported CFA offset or binning")
    require(all(n % 2 == 0 for n in image.shape), "expected even CFA dimensions")
    return image[y::2, x::2]


def read_image(path, demo, mask=False, sample=None, capture=None):
    payload = path.read_bytes()
    header = {}
    if path.suffix.lower() == ".npy" and demo:
        image = np.load(io.BytesIO(payload), allow_pickle=False)
    else:
        require(path.suffix.lower() in {".fits", ".fit", ".fts"}, f"{path.name}: expected a linear mono FITS file")
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise ValueError("reading FITS requires Astropy and NumPy in the offline Python environment") from exc
        with fits.open(io.BytesIO(payload), memmap=False) as hdus:
            hdus.verify("exception")
            for key in (*CAPTURE_KEYS, "BZERO", "BSCALE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2"):
                if key in hdus[0].header:
                    require(hdus[0].header.count(key) == 1, f"{path.name}: duplicate FITS {key}")
            image = hdus[0].data
            header = hdus[0].header
    require(image is not None and image.ndim == 2 and image.dtype.kind in "buif",
            f"{path.name}: expected one two-dimensional numeric image in the primary array")
    if mask:
        require(np.all((image == 0) | (image == 1)), f"{path.name}: bad mask must contain only 0 and 1")
    if capture is not None:
        for key in CAPTURE_KEYS:
            if key in header:
                value = header[key]
                require(type(value) in (str, float, int), f"{path.name}: invalid FITS {key}")
                if isinstance(value, float):
                    require(math.isfinite(value), f"{path.name}: non-finite FITS {key}")
                capture[key] = value
        if not demo:
            require({"INSTRUME", "EXPTIME", "DATE-OBS"}.issubset(capture)
                    and ("GAIN" in capture or "ISOSPEED" in capture),
                    f"{path.name}: missing camera, exposure, time or sensitivity metadata")
    return select_plane(image, header, sample, mask), hashlib.sha256(payload).hexdigest()


def pixel_digest(image):
    digest = hashlib.sha256(str(image.shape).encode("ascii"))
    for start in range(0, image.shape[0], 256):
        digest.update(np.ascontiguousarray(image[start:start + 256], dtype="<f8").tobytes())
    return digest.hexdigest()


def sky_stats(pixels):
    require(len(pixels) >= 30, "insufficient sky annulus pixels")
    median = np.median(pixels)
    robust_sigma = 1.4826 * np.median(np.abs(pixels - median))
    require(robust_sigma > 0, "sky noise unresolved in annulus")
    clean = np.abs(pixels - median) <= 4.5 * robust_sigma
    require(np.mean(clean) >= 0.98 and np.max(pixels) <= median + 8 * robust_sigma,
            "sky annulus contaminated")
    return float(np.mean(pixels[clean])), float(np.var(pixels[clean], ddof=1)), int(clean.sum())


def disk_contribution(x, y, radius):
    """Signed disk area between the center and (x,y), in pixel units."""
    a = np.minimum(np.abs(x), radius)
    b = np.minimum(np.abs(y), radius)
    corner = np.minimum(a, np.sqrt(np.maximum(0, radius**2 - b**2)))

    def segment(t):
        return 0.5 * (t * np.sqrt(np.maximum(0, radius**2 - t**2)) + radius**2 * np.arcsin(t / radius))

    return np.sign(x * y) * (b * corner + segment(a) - segment(corner))


def disk_weights(x, y, radius):
    """Exact overlaps with unit squares, assuming uniform signal inside each pixel."""
    return (disk_contribution(x + .5, y + .5, radius) - disk_contribution(x - .5, y + .5, radius)
            - disk_contribution(x + .5, y - .5, radius) + disk_contribution(x - .5, y - .5, radius))


def hfr(p, xp, yp, cx, cy, aperture):
    x = xp - cx
    y = yp - cy
    distance = np.hypot(x, y)
    half_diag = math.sqrt(.5)

    def enclosed(radius):
        full = distance <= radius - half_diag
        edge = (~full) & (distance < radius + half_diag)
        return p[full].sum() + np.dot(p[edge], disk_weights(x[edge], y[edge], radius))

    halfway = p.sum() / 2
    lo, hi = 0., 0.8 * aperture
    require(enclosed(hi) > halfway, "half-flux radius unresolved or aperture truncated")
    while hi - lo > 1.e-4:
        mid = (lo + hi) / 2
        if enclosed(mid) < halfway:
            lo = mid
        else:
            hi = mid
    return (hi + lo) / 2


def star(image, bad, x, y, settings):
    aperture, inner, outer, gain, saturation, min_snr, max_shift = settings
    pad = outer + max_shift + 1
    height, width = image.shape
    require(pad <= x < width - pad and pad <= y < height - pad, "aperture or sky annulus reaches image edge")
    x0, x1 = math.floor(x - pad), math.ceil(x + pad)
    y0, y1 = math.floor(y - pad), math.ceil(y + pad)
    values = image[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - x, yy - y)
    inspected = dist <= outer + max_shift
    if bad is not None:
        require(not np.any(bad[y0:y1, x0:x1][inspected]), "invalid pixel in aperture or sky region")
    require(np.all(np.isfinite(values[inspected])), "nonfinite pixel in aperture or sky region")
    require(np.max(values[inspected]) < saturation, "saturated pixel in aperture or sky region")
    background, variance, _ = sky_stats(values[(dist >= inner) & (dist <= outer)])
    seed = (dist <= aperture) & (values > background + 4 * math.sqrt(variance))
    weights = values[seed] - background
    require(len(weights) > 0 and weights.sum() > 0, "star centroid unresolved")
    cx, cy = (float(np.sum(grid[seed] * weights) / weights.sum()) for grid in (xx, yy))
    require(math.hypot(cx - x, cy - y) <= max_shift, "star centroid moved beyond match tolerance")
    dist = np.hypot(xx - cx, yy - cy)
    background, variance, n_sky = sky_stats(values[(dist >= inner) & (dist <= outer)])
    inside = dist <= aperture
    residual = values - background
    p = residual[inside]
    peak = float(p.max())
    # A significant secondary local maximum inside the aperture flags likely blending.
    centers = residual[1:-1, 1:-1]
    maxima = ((dist[1:-1, 1:-1] <= aperture) & (dist[1:-1, 1:-1] > 1.5)
              & (centers > max(8 * math.sqrt(variance), 0.18 * peak)))
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                maxima &= centers >= residual[dy:dy + centers.shape[0], dx:dx + centers.shape[1]]
    require(not maxima.any(), "secondary peak inside aperture")

    flux = float(p.sum())
    require(flux > 0, "stellar flux unresolved")
    n = p.size
    sky_mean_variance = variance / n_sky
    flux_variance = n * variance + flux / gain + n**2 * sky_mean_variance
    snr = flux / math.sqrt(flux_variance)
    require(snr >= min_snr, "stellar flux SNR below the required floor")
    wing = inside & (dist >= 0.8 * aperture)
    wing_flux = max(0.0, float(residual[wing].sum()))
    n_wing = int(wing.sum())
    wing_variance = n_wing * variance + wing_flux / gain + n_wing**2 * sky_mean_variance
    require(n_wing > 0 and wing_flux + 3 * math.sqrt(wing_variance) <= 0.02 * flux,
            "aperture has unresolved or truncated stellar wings")
    power = float(np.dot(p, p))
    noise_power = n * (variance + sky_mean_variance) + flux / gain
    require(0 < noise_power <= 0.25 * power, "stellar area is dominated by noise correction")
    area = (flux**2 - flux_variance) / (power - noise_power)
    require(1 <= area <= n, "corrected stellar area is outside physical pixel bounds")
    radius = hfr(p, xx[inside], yy[inside], cx, cy, aperture)
    require(radius >= 1.25 and area >= 14,
            "undersampled star on the selected plane, cannot distinguish focus from pixel phase")
    return {
        "center_xy": [cx, cy], "flux_adu": flux, "sky_adu": background,
        "sky_variance_adu2": variance, "sky_pixels": n_sky, "snr": snr,
        "hfr_px": radius,
        "area_px2": area, "noise_power_fraction": noise_power / power,
        "aperture_wing_flux_fraction_upper": (wing_flux + 3 * math.sqrt(wing_variance)) / flux,
    }


def asset(root, value):
    require(isinstance(value, str) and value.strip() and not Path(value).is_absolute(),
            "use a relative image or mask path")
    candidate = (root / value).resolve()
    require(candidate.is_relative_to(root.resolve()) and candidate.is_file(),
            f"{value}: missing image or mask inside bundle")
    return candidate


def reduce(path):
    payload = path.read_bytes()
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate image recipe key")
        return obj
    recipe = json.loads(payload, object_pairs_hook=unique)
    sample = recipe.get("cfa_sample")
    require(recipe["schema"] == SCHEMA and recipe["source"] in {"measured", "demonstration"},
            "optical image recipe is unfilled or unsupported")
    require(recipe["linear_mono_adu"] is True, "attest linear mono ADU inputs in the image recipe")
    keys = ("aperture_radius_px", "annulus_inner_px", "annulus_outer_px", "gain_e_per_adu",
            "saturation_adu", "min_snr", "max_centroid_shift_px")
    settings = tuple(finite(recipe[key], key) for key in keys)
    aperture, inner, outer, gain, saturation, min_snr, max_shift = settings
    require(3 <= aperture and aperture + 2 <= inner and inner + 2 <= outer <= 256,
            "use a fixed aperture ≥3 px and separated sky annulus (outer radius ≤256 px)")
    require(gain > 0 and saturation > 0 and min_snr >= 50 and 0 < max_shift <= 2,
            "invalid gain, saturation, SNR floor, or centroid-match radius")
    catalog = {}
    for item in recipe["stars"]:
        ident = item["id"]
        require(isinstance(ident, str) and ident.strip() and ident not in catalog,
                "star IDs must be nonempty and unique")
        catalog[ident] = (finite(item["x"], f"{ident} x"), finite(item["y"], f"{ident} y"))
    require(len(catalog) >= 3, "at least three independent fixed stars are required")
    centers = list(catalog.values())
    require(all(math.dist(a, b) > outer + aperture + 2 * max_shift
                for i, a in enumerate(centers) for b in centers[i + 1:]),
            "fixed star apertures overlap or enter one another's sky annuli")

    records, used_pixels = {}, set()
    shape = None
    for frame in recipe["frames"]:
        ident = frame["frame"]
        require(isinstance(ident, str) and ident.strip() and ident not in records, "frame IDs must be nonempty and unique")
        capture = {}
        image, file_sha = read_image(asset(path.parent, frame["file"]), recipe["source"] == "demonstration",
                                     sample=sample, capture=capture)
        if "file_sha256" in frame:
            require(frame["file_sha256"] == file_sha, f"{ident}: indexed FITS bytes changed")
        # Decoder limits are conservative upper bounds. The frame's raw code
        # range may be much smaller than its FITS container's integer range.
        limit = min([saturation] + [finite(capture[k], k) for k in LIMIT_KEYS if k in capture])
        require(limit > 0, f"{ident}: invalid FITS saturation or linearity limit")
        frame_settings = (aperture, inner, outer, gain, limit, min_snr, max_shift)
        if shape is None:
            shape = image.shape
        require(image.shape == shape, f"{ident}: image dimensions changed")
        pixel_sha = pixel_digest(image)
        require(pixel_sha not in used_pixels, f"{ident}: pixel data reused across frames")
        used_pixels.add(pixel_sha)
        mask, mask_sha = None, None
        if frame["bad_mask"] is not None:
            mask, mask_sha = read_image(asset(path.parent, frame["bad_mask"]), recipe["source"] == "demonstration",
                                        mask=True, sample=sample)
            require(mask.shape == image.shape, f"{ident}: bad mask shape differs from image")
        x_offset, y_offset = (finite(frame[axis], f"{ident}.{axis}") for axis in ("dx", "dy"))
        result = {}
        for name, (x, y) in catalog.items():
            try:
                result[name] = star(image, mask, x + x_offset, y + y_offset, frame_settings)
            except ValueError as exc:
                raise ValueError(f"{ident}/{name}: {exc}") from exc
        records[ident] = {"file_sha256": file_sha, "image_pixels_sha256": pixel_sha,
                          "mask_sha256": mask_sha, "capture": capture, "saturation_cutoff_adu": limit,
                          "stars": result}
    require(records, "image recipe has no frames")
    try:
        astropy_version = version("astropy")
    except PackageNotFoundError:
        astropy_version = None
    return {
        "schema": SCHEMA, "source": recipe["source"], "recipe_sha256": hashlib.sha256(payload).hexdigest(),
        "reducer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "numpy": np.__version__,
        "astropy": astropy_version, "cfa_sample": sample, "image_shape": list(shape), "frames": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path, help="new per-frame/per-star review receipt")
    args = parser.parse_args()
    try:
        receipt = reduce(args.recipe)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Stellar reduction blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
