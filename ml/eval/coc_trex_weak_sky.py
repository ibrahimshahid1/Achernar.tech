"""Research-only catalog photometry of compact optical structure in TREx."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment as alignment
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_tracks_pilot as tracks


CATALOG_SHA = "bc76fe01d7ff63d2c2b5f906a1fa9b6f2c103528de3bc33093fe5f491f59781f"
CATALOG_URL = "https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=I/239/hip_main"
EARLY = (0, 1, 2)
LATE = (3, 4, 5)
MAX_MAG = 4.5
MIN_MOVE = 4
PSF_SIGMA = 1.15
FILTER = (.85, 3.0)
MIN_SEPARATION = 8
LOCAL_RADIUS = 6
CONTROL_RADII = (6, 9, 12)
INJECT_DN = (.25, .5, 1., 2., 4., 8.)
ARTIFICIAL_SHIFT = (4, -3)
ANGLES = np.linspace(0, 2 * np.pi, 12, endpoint=False)
OFFSET = np.concatenate([np.zeros((1, 2))] + [
    radius * np.column_stack((np.sin(ANGLES), np.cos(ANGLES))) for radius in CONTROL_RADII
])
SHIFT_GRID = np.stack(np.meshgrid(np.arange(-LOCAL_RADIUS, LOCAL_RADIUS + 1),
                                 np.arange(-LOCAL_RADIUS, LOCAL_RADIUS + 1),
                                 indexing="ij"), axis=-1).reshape(-1, 2)
REVERSED = (5, 4, 3, 2, 1, 0)
PERMUTED = (2, 4, 0, 5, 1, 3)


def load_catalog(source):
    """Read the exact VizieR bright-star query and retain valid astrometry."""
    lines = trex.checked(source, CATALOG_SHA).decode().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("HIP\tVmag\t"))
    entries = []
    for line in lines[header + 3:]:
        if not line.strip():
            continue
        columns = [word.strip() for word in line.split("\t")]
        if len(columns) != 6:
            raise ValueError("Unexpected catalog schema")
        if all(columns):
            entries.append(tuple(map(float, columns)))
    catalog = np.asarray(entries)
    if (catalog.shape[1] != 6 or len(np.unique(catalog[:, 0])) != len(catalog)
            or not np.isfinite(catalog).all() or np.max(catalog[:, 1]) > MAX_MAG):
        raise ValueError("Invalid Hipparcos selection")
    return catalog[np.argsort(catalog[:, 0])]


def invert_directions(geometry, directions):
    """Invert calibrated ENU unit vectors with the native local pixel basis."""
    _, index = geometry.tree.query(directions)
    y, x = geometry.rows[index], geometry.columns[index]
    pixel = geometry.directions[y, x]
    dy = (geometry.directions[y + 1, x] - geometry.directions[y - 1, x]) / 2.
    dx = (geometry.directions[y, x + 1] - geometry.directions[y, x - 1]) / 2.
    jacobian = np.stack((dy, dx), axis=-1)
    delta = np.einsum("nij,nj->ni", np.linalg.pinv(jacobian), directions - pixel)
    coords = np.column_stack((y, x)) + delta
    valid = np.max(np.abs(delta), axis=1) <= .85
    coords[~valid] = np.nan
    return coords


def catalog_yx(catalog, geometry, site, seconds):
    """Project epoch-corrected ICRS positions using offline bundled IERS data."""
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    lat, lon = site
    location = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg)
    _, _, ra, dec, pm_ra, pm_dec = catalog.T
    source = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    result = []
    for t in seconds:
        time = Time(t, format="unix", scale="utc")
        years = time.tt.jyear - 1991.25
        moved = source.spherical_offsets_by(pm_ra * years * u.mas, pm_dec * years * u.mas)
        apparent = moved.transform_to(
            AltAz(obstime=time, location=location, pressure=0 * u.hPa)
        )
        vectors = alignment.unit_vectors(apparent.alt.deg, apparent.az.deg)
        yx = invert_directions(geometry, vectors)
        yx[apparent.alt.deg < 10] = np.nan
        result.append(yx)
    return np.stack(result)


def common_probes(projected, geometry):
    """Keep only isolated stars with full coverage for every epoch and placebo."""
    finite = np.isfinite(projected).all(axis=(0, 1, 3))
    displacement = np.linalg.norm(projected[:, -1] - projected[:, 0], axis=-1).min(axis=0)
    inward = ndimage.distance_transform_edt(geometry.core)
    for parity in projected:
        for epoch in parity:
            # Exclude close pairs regardless of which would otherwise be retained.
            members = np.flatnonzero(np.isfinite(epoch).all(axis=-1))
            nearest = cdist(epoch[members], epoch[members])
            np.fill_diagonal(nearest, np.inf)
            finite[members] &= nearest.min(axis=1) >= MIN_SEPARATION
            edge = ndimage.map_coordinates(inward, epoch[members].T, order=1, prefilter=False)
            finite[members] &= edge >= max(CONTROL_RADII) + 4
    return finite & (displacement >= MIN_MOVE)


def stack_minutes(minutes, frames):
    """Average each archive minute separately by disjoint exposure parity."""
    plates, times, ranges = [], [], []
    for parity in (0, 1):
        fold, fold_times, fold_ranges = [], [], []
        for minute in tracks.MINUTES:
            rows = [frames[name] for slot, name in sorted(minutes[minute].items()) if slot % 2 == parity]
            if len(rows) != trex.SLOTS // 2:
                raise ValueError("Incomplete disjoint epoch stack")
            times_s = [trex.utc(row["utc"]).timestamp() for row, _ in rows]
            fold.append(np.mean([image for _, image in rows], axis=0, dtype=np.float64))
            fold_times.append(np.mean(times_s))
            fold_ranges.append(np.ptp(times_s))
        plates.append(np.stack(fold))
        times.append(fold_times)
        ranges.append(fold_ranges)
    return np.stack(plates), np.asarray(times), np.asarray(ranges)


def point_response(plates):
    """Return a compact-scale filtered signal after exact removal of static texture."""
    centered = plates - plates.mean(axis=0)
    return (ndimage.gaussian_filter(centered, (0., FILTER[0], FILTER[0]))
            - ndimage.gaussian_filter(centered, (0., FILTER[1], FILTER[1])))


def photometry(fields, stars, offsets):
    """Sample a raster-aligned matched-filter response at known projected positions."""
    return np.stack([
        ndimage.map_coordinates(image, (points[None] + offsets[:, None]).transpose(2, 0, 1),
                                order=1, prefilter=False)
        for image, points in zip(fields, stars, strict=True)
    ])


def trim_weights(magnitudes):
    """Limit the influence of even the brightest stars."""
    return np.clip(10 ** (-.2 * (magnitudes - MAX_MAG)), 1, 3)


def summarize_sample(response, weights):
    """Compare on-catalog response to identically sampled local off-catalog probes."""
    actions = np.average(response, axis=-1, weights=weights)
    aggregate = actions.mean(axis=0)
    med = np.median(aggregate[1:])
    mad = 1.4826 * np.median(np.abs(aggregate[1:] - med))
    return dict(
        matched_dn=float(aggregate[0]), placebo_median_dn=float(med),
        placebo_max_dn=float(aggregate[1:].max()), placebo_mad_dn=float(mad),
        excess_dn=float(aggregate[0] - med),
        exceeds_all_local_placebos=bool(aggregate[0] > aggregate[1:].max()),
        placebos_equal_or_greater=int(np.count_nonzero(aggregate[1:] >= aggregate[0])),
    )


def peak_offsets(fields, points, weights):
    """Diagnostic per-epoch look at the full integer shift grid."""
    response = np.average(photometry(fields, points, SHIFT_GRID), axis=-1, weights=weights)
    best = SHIFT_GRID[response.argmax(axis=1)]
    center = np.flatnonzero(np.all(SHIFT_GRID == 0, axis=1))[0]
    return [
        dict(best_offset_yx=offset.tolist(), center_dn=float(row[center]), best_dn=float(row.max()))
        for row, offset in zip(response, best, strict=True)
    ]


def gaussians(shape, stars, *, amplitude=1.):
    """Rasterize a unit-peak compact profile around subpixel centers."""
    image = np.zeros(shape, dtype=float)
    radius = 5
    for center_y, center_x in stars:
        y, x = int(center_y), int(center_x)
        yy, xx = np.mgrid[y-radius:y+radius+1, x-radius:x+radius+1]
        image[yy, xx] += amplitude * np.exp(-((yy - center_y)**2 + (xx - center_x)**2)
                                              / (2 * PSF_SIGMA**2))
    return image


def measure(plates, points, magnitudes):
    """Evaluate exact catalog trajectories, local off-trails and wrong-time trajectories."""
    fields = point_response(plates)
    weights = trim_weights(magnitudes)
    signal = photometry(fields, points, OFFSET)
    epoch_groups = {"early": EARLY, "late": LATE, "all": range(len(tracks.MINUTES))}
    groups = {name: summarize_sample(signal[list(indices)], weights)
              for name, indices in epoch_groups.items()}
    rivals = {
        "reversed_time": photometry(fields, points[list(REVERSED)], OFFSET[:1]),
        "permuted_time": photometry(fields, points[list(PERMUTED)], OFFSET[:1]),
        "stationary_middle_detector": photometry(fields, np.repeat(points[2:3], len(points), axis=0), OFFSET[:1]),
    }
    null = {name: float(np.average(response, axis=-1, weights=weights).mean()) for name, response in rivals.items()}
    compact_response = signal[:, 0] - np.median(signal[:, 1:], axis=1)
    quadrants = (points[..., 0] > alignment.CENTER) * 2 + (points[..., 1] > alignment.CENTER)
    sky_regions = {}
    for region in range(4):
        include = quadrants == region
        sky_regions[str(region)] = dict(samples=int(include.sum()),
                                         mean_excess_dn=float(compact_response[include].mean()) if include.any() else None)
    bright = {}
    for label, use in (("V_at_most_2.5", magnitudes <= 2.5), ("V_above_2.5", magnitudes > 2.5)):
        bright[label] = dict(stars=int(use.sum()), measure=summarize_sample(signal[..., use], weights[use])
                             if use.any() else None)

    injection_path = points + (8., -8.)
    injected = np.stack([gaussians(plates.shape[1:], row) for row in injection_path])
    # The operator is linear. Adding the filtered unit injection is equivalent
    # to rerunning foreground subtraction and filtering for every input amplitude.
    base = photometry(fields, injection_path, OFFSET[:1])
    # Keep the controls in the pre-qualified aperture of the nominal path by
    # measuring them at the original catalog probes.
    unit = photometry(point_response(injected), injection_path, OFFSET[:1])
    stationary = np.repeat(injected[:1], len(injected), axis=0) * INJECT_DN[-1]
    injection_base = np.concatenate((base, signal[:, 1:]), axis=1)
    injections = {}
    for amplitude in INJECT_DN:
        added = injection_base.copy()
        added[:, :1] += amplitude * unit
        injections[str(amplitude)] = summarize_sample(added, weights)

    target_shifted = plates.copy()
    moved = ndimage.shift(plates[-1], ARTIFICIAL_SHIFT, order=1, mode="nearest", prefilter=False)
    target_shifted[-1] = np.where(alignment.R <= alignment.RADIUS + 1, moved, plates[-1])
    original_offsets = peak_offsets(fields, points, weights)
    shifted_offsets = peak_offsets(point_response(target_shifted), points, weights)[-1]
    return dict(
        groups=groups, temporal_placebos_dn=null, quadrants=sky_regions, magnitudes=bright,
        epoch_peak_offsets=original_offsets, target_interior_shift_control=shifted_offsets,
        off_catalog_injection_baseline=summarize_sample(injection_base, weights),
        off_catalog_injection_dn=injections,
        constant_detector_injection_max_abs_difference_dn=float(np.max(np.abs(point_response(plates + stationary) - fields))),
        expected_trajectory_preferred=bool(
            all(item["exceeds_all_local_placebos"] for item in groups.values())
            and groups["all"]["matched_dn"] > max(null.values())
        ),
    )


def run(prior, study, catalog, out):
    if out.exists():
        raise FileExistsError(out)
    bright = load_catalog(catalog)
    results = {}
    for camera in sorted(pilot.MAPS):
        minutes, frames, identity = tracks.native_roster(prior, study, camera=camera)
        geometry, map_info = pilot.load_geometry(
            prior / "trex/calibration", camera, [row for row, _ in frames.values()], identity,
        )
        plates, times, windows = stack_minutes(minutes, frames)
        projected = np.stack([catalog_yx(bright, geometry, map_info["skymap_lat_lon"], seconds) for seconds in times])
        select = common_probes(projected, geometry)
        if not select.any():
            raise ValueError("No common catalog support for this station-night")
        probes = projected[:, :, select]
        groups = [measure(fields, points, bright[select, 1]) for fields, points in zip(plates, probes, strict=True)]
        first, last = times.min(), times.max()
        results[camera] = dict(
            night=datetime.fromtimestamp(first, timezone.utc).date().isoformat(),
            frames=len(frames), epoch_minutes=tracks.MINUTES,
            first_to_last_fold_seconds=float(last - first),
            longest_within_stack_seconds=float(windows.max()),
            median_first_to_last_sidereal_px=float(np.median(np.linalg.norm(probes[:, -1] - probes[:, 0], axis=-1))),
            stars=int(select.sum()), calibration=map_info,
            median_core_luma_dn=np.median(plates[:, :, geometry.core], axis=-1).tolist(),
            residual_core_rms_dn=np.sqrt(np.mean(np.array([point_response(fold) for fold in plates])[:, :, geometry.core]**2,
                                                axis=-1)).tolist(),
            folds=groups,
            preferred_in_both_folds=all(group["expected_trajectory_preferred"] for group in groups),
        )
    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False, catalog_stars=len(bright),
        source=dict(
            catalog=dict(url=CATALOG_URL, sha256=CATALOG_SHA), code=sha256_file(__file__),
            signed_pilot=trex.PILOT, signed_matched=pilot.MATCHED_MANIFEST,
            skymaps={camera: row[2] for camera, row in pilot.MAPS.items()},
            roster_code=sha256_file(tracks.__file__), calibration_code=sha256_file(pilot.__file__),
        ),
        design=dict(
            magnitude_max=MAX_MAG, minimum_span_px=MIN_MOVE, minimum_neighbor_px=MIN_SEPARATION,
            compact_filter_sigma_px=FILTER, psf_injection_sigma_px=PSF_SIGMA,
            control_radii_px=CONTROL_RADII, azimuth_controls=len(ANGLES), early_epochs=EARLY,
            late_epochs=LATE, reverse_epochs=REVERSED, permuted_epochs=PERMUTED,
            target_interior_shift_yx=ARTIFICIAL_SHIFT, injections_peak_dn=INJECT_DN,
        ),
        limitations=[
            "One station-night per camera. Odd and even frames are disjoint and share minute-level scene and detector conditions.",
            "Per-epoch peak offsets are descriptive grid maxima. Placebo ranks are diagnostic and do not estimate false-positive rates.",
            "Probe selection uses official skymap geometry and catalog magnitude, with vacuum AltAz and no fitted pointing parameters.",
            "Injections are equal-peak synthetic Gaussian sources added after delivery and stack formation. They do not model quantization, saturation or transparency.",
            "Optical evidence cannot verify peripheral registration, independent capture, or operational eligibility.",
        ],
        stations=results,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "catalog", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
