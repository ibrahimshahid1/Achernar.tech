"""BGE v2 noise map masked_local_v2 (docs/bge-v2-spec.md §3, §5; amendment
A-1): cell floor, source mask and pass 2, local validity, refinement record,
configuration hashes.

Seeded synthetic frames; correctness checks against SEP 1.4.1 and the spec,
not on-sky accuracy. No held-out (ho_*) scenario is used.
"""

import numpy as np
import pytest

from ml.labels import psf_measure as pm

V1 = pm.SepBackgroundParams(noise_policy="frame_wide_v1")
V2 = pm.SepBackgroundParams()
V1_SHA256 = "80eab0fbae4abf9f60f348adb7de3004067a3873cca29f996289e9dc14040b84"
V2_SHA256 = "97bd28741f79a184aa55d8e64e8f368ffd1eb71e07b2338cc0b99ed60832a6f4"
V2_JSON = (
    '{"bh":64,"bw":64,"fh":3,"fthresh":0.0,"fw":3,"library":"sep","library_version":"1.4.1","maskthresh":0.0,'
    '"method":"sep_spatial_mesh","method_version":1,"min_meshes_per_axis":2,"noise_policy":"masked_local_v2",'
    '"rms_validity":{"fraction":0.5,"max_invalid_fraction":0.25,"rule":"local_cell_min"},'
    '"source_mask":{"ellipse_scale":3.0,"max_fraction":0.5,"minarea":5,"thresh_sigma":2.0}}'
)
REFINEMENT_KEYS = {"noise_policy", "pass2_used", "pass2_skipped_reason", "source_mask_objects", "source_mask_pixels",
                   "source_mask_fraction", "invalid_rms_pixels", "invalid_rms_fraction", "detection_area_fraction"}


@pytest.fixture(scope="module")
def sep():
    return pm.require_sep()


def _ridge(amplitude=600.0, seed=5, size=512):
    ys, xs = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(seed)
    return 1000.0 + amplitude * np.exp(-(((xs - 256) / 60.0) ** 2)) + rng.normal(0, 5.0, xs.shape), xs, ys


def _star(xs, ys, cx, cy, amp=3000.0, sigma=1.8):
    return amp * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma * sigma))


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def test_v1_hash_unchanged_and_v2_hash_pinned():
    assert V1.config_sha256() == V1_SHA256
    assert pm.canonical_json(V2.config()) == V2_JSON
    assert V2.config_sha256() == V2_SHA256
    with pytest.raises(ValueError):
        pm.SepBackgroundParams(noise_policy="local")
    with pytest.raises(ValueError):
        pm.SepBackgroundParams(rms_max_invalid_fraction=1.5)


# --------------------------------------------------------------------------
# Cell floor (spec §3.2)
# --------------------------------------------------------------------------


def test_cell_lower_node_formula_at_frame_edges():
    lower = pm._cell_lower_nodes(256, 64, 4)
    # Nodes at 32, 96, 160, 224: left of the first node -> cell 0; the last
    # cell (2) covers everything right of node 2, clamped to nx - 2.
    assert list(lower[[0, 31, 32, 95, 96, 159, 160, 224, 255]]) == [0, 0, 0, 0, 1, 1, 2, 2, 2]
    # A partial last mesh (w = 200, nx = 4): still clamped to nx - 2.
    assert pm._cell_lower_nodes(200, 64, 4)[-1] == 2
    # Single-node axis: always 0.
    assert set(pm._cell_lower_nodes(50, 64, 1)) == {0}


def test_cell_floor_takes_the_cell_minimum_and_falls_back_globally():
    sigmas = np.array([[5.0, 6.0, 7.0],
                       [8.0, 0.0, 9.0]])  # ny = 2, nx = 3
    floor = pm.cell_floor_map(sigmas, (128, 192), (64, 64))
    assert floor.dtype == np.float32 and floor.shape == (128, 192)
    assert floor[0, 0] == 5.0             # cell (0,0): nodes 5, 6, 8, 0 -> 5 (0 is not positive)
    assert floor[127, 191] == 6.0         # cell (1,0)... x right of node 1: nodes 6, 7, 0, 9 -> 6
    nonpositive = np.array([[0.0, 0.0, 4.0], [-1.0, np.nan, 3.0]])
    floor = pm.cell_floor_map(nonpositive, (128, 192), (64, 64))
    assert floor[0, 0] == 3.0             # no positive node in the cell: global minimum positive
    assert floor[0, 191] == 3.0
    assert pm.cell_floor_map(np.zeros((2, 3)), (128, 192), (64, 64)) is None


def test_cell_floor_on_single_mesh_axes():
    sigmas = np.array([[4.0, 2.0, 6.0]])  # ny = 1: the +1 row is dropped
    floor = pm.cell_floor_map(sigmas, (40, 192), (64, 64))
    assert np.all(floor[:, :96] == 2.0) and np.all(floor[:, 160:] == 2.0)
    floor = pm.cell_floor_map(np.array([[3.0], [1.5]]), (128, 50), (64, 64))  # nx = 1
    assert np.all(floor == 1.5)


# --------------------------------------------------------------------------
# Background passes and validity
# --------------------------------------------------------------------------


def test_v1_policy_is_byte_identical_and_has_no_refinement(sep):
    image, xs, ys = _ridge(0.0)
    image = image + _star(xs, ys, 100, 100)
    a = pm.estimate_spatial_background(image, params=V1)
    raw = sep.Background(np.ascontiguousarray(image, dtype=np.float32), bw=64, bh=64, fw=3, fh=3)
    np.testing.assert_array_equal(a.background_map, raw.back(dtype=np.float32))
    assert a.refinement is None and a.invalid_mask is None and a.noise_policy == "frame_wide_v1"
    assert a.provenance()["refinement"] is None


def test_source_mask_and_pass2(sep):
    image, xs, ys = _ridge(0.0, seed=3)
    for cx, cy in ((100, 100), (300, 200), (400, 400)):
        image += _star(xs, ys, cx, cy, amp=20000.0, sigma=3.0)
    bg = pm.estimate_spatial_background(image)
    r = bg.refinement
    assert set(r) == REFINEMENT_KEYS and r["pass2_used"] and r["pass2_skipped_reason"] is None
    assert r["source_mask_objects"] == 3 and r["source_mask_pixels"] > 3 * 50
    assert r["source_mask_fraction"] == pytest.approx(r["source_mask_pixels"] / image.size)
    assert (r["invalid_rms_pixels"], r["detection_area_fraction"]) == (0, 1.0)
    # Reproduce the spec steps by hand: R_mask = fmax(R1, floor), extraction
    # at 2 sigma without deblending/cleaning, M_src = segmentation + SEP
    # ellipses at r = 3, pass 2 = SEP with that mask.
    v1 = pm.estimate_spatial_background(image, params=V1)
    floor = pm.cell_floor_map(pm.mesh_sigma_grid(v1.raw_rms_map, (64, 64))[0], image.shape, (64, 64))
    data_sub = np.ascontiguousarray(image - v1.background_map, dtype=np.float32)
    objects, seg = sep.extract(data_sub, 2.0, err=np.fmax(v1.raw_rms_map, floor).astype(np.float32), minarea=5,
                               filter_kernel=pm.SepDetectionParams().kernel_array(), filter_type="conv",
                               deblend_cont=1.0, clean=False, segmentation_map=True)
    mask = pm.build_source_mask(sep, objects, seg, 3.0)
    ellipses = np.zeros(seg.shape, np.uint8)
    sep.mask_ellipse(ellipses, objects["x"], objects["y"], objects["a"], objects["b"], objects["theta"], r=3.0)
    assert len(objects) == 3 and ellipses.sum() > 0
    np.testing.assert_array_equal(mask, (seg > 0) | ellipses.astype(bool))
    assert int(mask.sum()) == r["source_mask_pixels"]
    b2 = sep.Background(np.ascontiguousarray(np.where(mask, 0, image), dtype=np.float32),
                        mask=mask.astype(np.uint8), maskthresh=0.0, bw=64, bh=64, fw=3, fh=3)
    np.testing.assert_array_equal(bg.background_map, b2.back(dtype=np.float32))
    np.testing.assert_array_equal(bg.rms_map, b2.rms(dtype=np.float32))


def test_experimental_mesh_support_keeps_detector_mask_and_original_limits(sep, monkeypatch):
    shape = (140, 135)  # partial right and bottom meshes
    detector = np.zeros(shape, dtype=bool)
    detector[0, -1] = True
    detector[64:128, 64:128] = True  # unsupported before pass 2
    source = np.zeros(shape, dtype=bool)
    source[:64, -7:] = True  # push one partial tile below half support
    source[:22, :64] = True  # retain useful masking on a supported tile
    image = np.random.default_rng(11803).normal(1000.0, 7.0, shape).astype(np.float32)
    image[detector] = np.nan
    monkeypatch.setattr(pm, "_source_mask_extract", lambda *args: ([object()], None))
    monkeypatch.setattr(pm, "build_source_mask", lambda *args: source.copy())

    params = pm.SepBackgroundParams(noise_policy="masked_local_v2_1")
    original = pm.estimate_spatial_background(image)
    candidate = pm.estimate_spatial_background(image, params=params)
    assert candidate.meshes_supported == original.meshes_supported + 1
    assert candidate.meshes_supported == candidate.meshes_total - 1
    assert candidate.refinement["restored_source_mask_meshes"] == 1
    assert candidate.refinement["source_mask_pixels"] == original.refinement["source_mask_pixels"]
    assert pm.labeller_label_version(params, pm.StarGateParams()) not in pm.READABLE_LABEL_VERSIONS

    effective = detector | source
    effective[:64, -7:] = detector[:64, -7:]
    expected = sep.Background(np.where(effective, 0.0, image), mask=effective.astype(np.uint8),
                              bw=64, bh=64, fw=3, fh=3)
    np.testing.assert_array_equal(candidate.background_map, expected.back(dtype=np.float32))
    np.testing.assert_array_equal(candidate.raw_rms_map, expected.rms(dtype=np.float32))

    tight = pm.SepBackgroundParams(noise_policy="masked_local_v2_1", source_mask_max_fraction=1e-4)
    refusal = pm.estimate_spatial_background(image, params=tight)
    assert refusal.refinement["pass2_skipped_reason"] == "source_mask_too_large"
    assert "restored_source_mask_meshes" not in refusal.refinement


def test_pass2_is_skipped_for_a_giant_source_mask(sep):
    """A dense field (529 stars every 11 px): segmentation plus 3x ellipses
    cover more than half of the frame."""
    ys, xs = np.mgrid[0:256, 0:256]
    rng = np.random.default_rng(9)
    image = 1000.0 + rng.normal(0, 5.0, xs.shape)
    for cx in range(6, 256, 11):
        for cy in range(6, 256, 11):
            image = image + _star(xs, ys, cx, cy)
    bg = pm.estimate_spatial_background(image)
    r = bg.refinement
    assert not r["pass2_used"] and r["pass2_skipped_reason"] == "source_mask_too_large"
    assert r["source_mask_fraction"] > 0.5 and "source_mask_too_large" in bg.reasons
    v1 = pm.estimate_spatial_background(image, params=V1)
    np.testing.assert_array_equal(bg.background_map, v1.background_map)  # pass 1 kept
    # The max-fraction parameter is what decides (here a small frame of stars).
    small, sxs, sys_ = _ridge(0.0, seed=4, size=256)
    small = small + _star(sxs, sys_, 128, 128, amp=2e4, sigma=3.0)
    tight = pm.SepBackgroundParams(source_mask_max_fraction=1e-4)
    assert pm.estimate_spatial_background(small, params=tight).refinement["pass2_skipped_reason"] == \
        "source_mask_too_large"


def test_source_mask_failure_keeps_pass1(sep):
    image, xs, ys = _ridge(0.0, seed=6, size=256)
    image = image + _star(xs, ys, 128, 128, amp=2e4, sigma=3.0)
    tiny = pm.SepDetectionParams(pixstack=10)
    bg = pm.estimate_spatial_background(image, detection_params=tiny)
    assert bg.refinement["pass2_skipped_reason"] == "source_mask_failed" and "source_mask_failed" in bg.reasons
    assert bg.refinement["source_mask_objects"] is None and bg.noise_measured


def test_undefined_floor_is_noise_unresolved(sep):
    image = np.full((256, 256), 200.0)
    bg = pm.estimate_spatial_background(image)
    assert bg.refinement["pass2_skipped_reason"] == "noise_unresolved"
    assert bg.noise_status == "unresolved" and "zero_empirical_scatter" in bg.reasons
    assert bg.refinement["invalid_rms_pixels"] is None


def test_local_invalid_pixels_are_masked_and_tallied(sep):
    """amp-600 ridge (D-018 fixture): the undershoot is two narrow bands; the
    noise is measured, those pixels join the extraction mask, and a star
    whose measurement support touches them is invalid_noise_support."""
    image, xs, ys = _ridge(600.0)
    bands = pm.estimate_spatial_background(image).invalid_mask
    assert bands is not None and bands[:, 452:462].all() and not bands[:, 470:].any()
    image = image + _star(xs, ys, 472, 256) + _star(xs, ys, 256, 128)
    sources, label = pm.measure_frame_sep(image, fit_fwhm=False)
    assert label.background["noise_status"] == "measured" and "rms_map_locally_invalid" in label.reasons
    near = [s for s in sources if abs(s.x - 472) < 2]
    clean = [s for s in sources if abs(s.x - 256) < 2]
    assert near and near[0].rejections == [pm.Rejection.INVALID_NOISE_SUPPORT.value]
    assert clean and clean[0].valid
    refinement = label.background["refinement"]
    assert refinement["invalid_rms_fraction"] < 0.25
    assert refinement["detection_area_fraction"] == pytest.approx(1.0 - refinement["invalid_rms_fraction"])
    # The Rust-parity gates tally the same star.
    from ml.eval.bge import python_methods as PM

    est = PM.python_sep_variant_background(image, {}, "masked_local_v2")
    out = PM.detect_and_gate(image, {}, est, pm.StarGateParams())
    assert out["rejections"]["invalid_noise_support"] == 1 and out["n_accepted"] == 1


def test_frame_wide_fallback_above_the_invalid_fraction(sep):
    image, _, _ = _ridge(800.0)
    measured = pm.estimate_spatial_background(image)
    frac = measured.refinement["invalid_rms_fraction"]
    assert measured.noise_measured and 0.0 < frac < 0.25
    strict = pm.SepBackgroundParams(rms_max_invalid_fraction=frac / 2)
    bg = pm.estimate_spatial_background(image, params=strict)
    assert bg.noise_status == "unresolved" and bg.reasons == ("invalid_rms_map",)
    assert bg.rms_map is None and bg.invalid_mask is None
    assert bg.refinement["invalid_rms_fraction"] == pytest.approx(frac)
    sources, label = pm.measure_frame_sep(image, background_params=strict, fit_fwhm=False)
    assert sources == [] and label.status == "unavailable"


def test_local_bound_is_against_the_cell_floor_not_the_global_minimum():
    rms = np.full((128, 192), 6.0, dtype=np.float32)
    rms[10, 10] = 2.9    # below 0.5 * 6 (its cell floor): invalid
    rms[10, 180] = 2.9   # cell floor there is 6 as well
    rms[100, 100] = 3.1  # above 0.5 * 6
    sigmas = np.array([[6.0, 6.0, 6.0], [6.0, 6.0, 6.0]])
    v = pm.local_rms_validity(rms, np.ones(rms.shape, bool), sigmas, (64, 64), 0.5)
    assert v["count_below_local_bound"] == 2 and v["invalid_mask"][10, 10] and not v["invalid_mask"][100, 100]
    sigmas[0, 0] = 1.0   # one quiet mesh lowers only its own cells' floor
    v = pm.local_rms_validity(rms, np.ones(rms.shape, bool), sigmas, (64, 64), 0.5)
    assert not v["invalid_mask"][10, 10] and v["invalid_mask"][10, 180]


def test_amendment_a1_extraction_noise_and_the_sep_first_row_defect(sep):
    """SEP 1.4.1 thresholds masked pixels of the first image row against
    their own (negative) noise value; A-1 hands it the cell floor there."""
    rng = np.random.default_rng(0)
    data = rng.normal(0, 5, (200, 200)).astype(np.float32)
    noise = np.full(data.shape, 5.0, np.float32)
    mask = np.zeros(data.shape, np.uint8)
    mask[0:3, 20:60] = mask[100:103, 20:60] = 1
    noise[mask.astype(bool)] = -1.0
    data[mask.astype(bool)] = 0.0
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32)
    junk = sep.extract(data, 5.0, err=noise, mask=mask, maskthresh=0.0, minarea=5, filter_kernel=kernel,
                       filter_type="conv")
    assert len(junk) == 1 and int(junk["ymin"][0]) == int(junk["ymax"][0]) == 0
    floored = np.where(mask.astype(bool), np.float32(5.0), noise)
    assert len(sep.extract(data, 5.0, err=floored, mask=mask, maskthresh=0.0, minarea=5, filter_kernel=kernel,
                           filter_type="conv")) == 0
    # The SpatialBackground hands SEP the floor on every masked pixel and
    # keeps the reported R map unchanged.
    image, _, _ = _ridge(800.0)
    bg = pm.estimate_spatial_background(image)
    err = bg.extraction_rms()
    masked = bg.extraction_mask()
    np.testing.assert_array_equal(err[masked], bg.rms_floor_map[masked])
    np.testing.assert_array_equal(err[~masked], bg.rms_map[~masked])
    assert (bg.rms_map[masked] < 0).any() and (err > 0).all()
    assert pm.estimate_spatial_background(image, params=V1).extraction_rms() is None  # v1: unresolved here


def test_ridge_selector_requires_both_flanks_and_majority_support():
    """Outliers, gradients, partial edge tiles and masks cannot vote as ridges."""
    rng = np.random.default_rng(11804)
    data = rng.normal(1000, 5, (6 * 64 + 29, 7 * 64 + 9)).astype(np.float32)
    excluded = np.zeros_like(data, dtype=bool)
    data[-29:, :] += 500
    data[:, -9:] += 500
    data[10:25, 190:260] += 2000
    assert not pm._has_extended_ridge(data, excluded, 64, 64)
    assert not pm._has_extended_ridge(data + np.arange(data.shape[1]), excluded, 64, 64)
    data[:3 * 64, 192:256] += 300
    assert not pm._has_extended_ridge(data, excluded, 64, 64)
    data[3 * 64:4 * 64, 192:256] += 300
    assert pm._has_extended_ridge(data, excluded, 64, 64)
    assert pm._has_extended_ridge(data.T, excluded.T, 64, 64)
    excluded[3 * 64:4 * 64, 192:225] = True
    assert not pm._has_extended_ridge(data, excluded, 64, 64)


def test_adaptive_mesh_provenance_and_smooth_sky_equivalence(sep):
    old = pm.SepBackgroundParams(noise_policy="masked_local_v2_1")
    new = pm.SepBackgroundParams(noise_policy="masked_local_v2_2")
    assert pm.labeller_label_version(new, pm.StarGateParams()) not in pm.READABLE_LABEL_VERSIONS
    assert new.config_sha256() != old.config_sha256()
    image, xs, ys = _ridge(amplitude=0.0)
    image += _star(xs, ys, 150, 180, sigma=16)
    base = pm.estimate_spatial_background(image, params=old)
    smooth = pm.estimate_spatial_background(image, params=new)
    assert smooth.refinement["effective_mesh_px"] == [64, 64]
    np.testing.assert_array_equal(smooth.background_map, base.background_map)
    np.testing.assert_array_equal(smooth.raw_rms_map, base.raw_rms_map)
    ridge, _, _ = _ridge()
    ridge[:7, :] = np.nan
    adapted = pm.estimate_spatial_background(ridge, params=new)
    assert adapted.config_sha256 == smooth.config_sha256 == new.config_sha256()
    assert adapted.refinement["effective_mesh_px"] == [16, 16]
    assert adapted.mesh_grid == (32, 32)
    assert adapted.extraction_mask()[:7, :].all()


@pytest.mark.parametrize("bw,fw,expected_bw,expected_fw", [(64, 3, 16, 5), (64, 1, 16, 1), (32, 3, 32, 3)])
def test_ridge_grid_matches_explicit_sep_parameters(sep, bw, fw, expected_bw, expected_fw):
    image, _, _ = _ridge()
    adaptive = pm.SepBackgroundParams(noise_policy="masked_local_v2_2", bw=bw, bh=bw, fw=fw, fh=fw)
    explicit = pm.SepBackgroundParams(noise_policy="masked_local_v2_1", bw=expected_bw, bh=expected_bw,
                                      fw=expected_fw, fh=expected_fw)
    result = pm.estimate_spatial_background(image, params=adaptive)
    reference = pm.estimate_spatial_background(image, params=explicit)
    assert result.refinement["effective_mesh_px"] == [expected_bw, expected_bw]
    assert result.config["bw"] == bw and result.config["fw"] == fw
    np.testing.assert_array_equal(result.background_map, reference.background_map)
    np.testing.assert_array_equal(result.raw_rms_map, reference.raw_rms_map)


def test_continuum_masks_partial_blocks_and_counts_effective_changes():
    from ml.labels import ridge_continuum as rc

    y, _ = np.mgrid[:119, :129]
    image = (900 + 400 * np.exp(-((y - 58) / 20)**2)
             + np.random.default_rng(1984).normal(0, 5, y.shape)).astype(np.float32)
    mask = np.zeros_like(image, dtype=bool)
    mask[:, -1] = mask[-1, :] = True
    mask[27:30, 67:71] = True
    original = rc.prepare(image, mask)
    image[mask] = np.nan
    masked = rc.prepare(image, mask)
    assert original is not None and masked is not None
    np.testing.assert_array_equal(original.means, masked.means)
    np.testing.assert_array_equal(original.weights, masked.weights)
    assert original.sigma == masked.sigma
    level = np.full_like(image, 900)
    changed = masked.apply(level)
    assert changed == np.count_nonzero(level != 900) > 0
    assert np.all(level[mask] == 900)
    # Corrections below one stored float32 step do not count as changes.
    masked.means[:] = 900.000001
    masked.sigma = 1e-8
    assert masked.apply(np.full_like(image, 900)) == 0


def test_continuum_requires_both_flanks_without_crossing_a_detector_gap():
    from ml.labels import ridge_continuum as rc

    means = np.zeros((16, 28))
    means[:, 8:20] = 100
    protected = np.zeros_like(means, dtype=bool)
    assert rc._spans(means, protected, 1)
    means[:, 12:16] = np.nan
    assert not rc._spans(means, ~np.isfinite(means), 1)
    assert not rc._spans(means.T, ~np.isfinite(means.T), 1)


def test_continuum_requires_multiple_patches_with_aligned_gradients():
    from ml.labels import ridge_continuum as rc

    y, x = np.mgrid[:12, :36]
    protected = np.zeros_like(x, dtype=bool)
    assert rc._coherent(x.astype(float), protected, 0.5)
    radial = ((x % 12) - 5.5)**2 + (y - 5.5)**2
    assert not rc._coherent(radial, protected, 0.5)
    protected[:, :12] = True
    assert not rc._coherent(x.astype(float), protected, 0.5)


def test_curvature_requires_extended_aligned_structure():
    from ml.labels import ridge_continuum as rc

    y, x = np.mgrid[:64, :64]
    stripe = 500 * np.exp(-((x - 31) / 1.8)**2)
    center = 500 * np.exp(-((x - 31)**2 + (y - 31)**2) / 1.8**2)
    assert rc._continuation(stripe, 1)[:, 31].all()
    assert rc._continuation(stripe.T, 1)[31].all()
    assert not rc._continuation(center, 1).any()
    assert not rc._continuation(np.zeros_like(stripe), 1).any()


def test_curvature_fit_preserves_quadratics_and_excludes_whole_mask_stencil():
    from ml.labels import ridge_continuum as rc

    y, x = np.mgrid[:17, :19]
    sky = (900 + x*x + 2*y*y + x*y).astype(np.float32)
    masked = np.zeros_like(sky, dtype=bool)
    masked[8, 9] = True
    masked[:, -1] = True
    sky[masked] = np.nan
    level = np.full_like(sky, 800)
    coarse = rc.Continuum(np.full((4, 4), 900.), np.ones((4, 4)), 1, masked)
    fit = rc.Curvature(sky, coarse, np.ones((4, 4)))
    changed = fit.apply(level)
    assert changed == np.count_nonzero(level != 800)
    assert np.all(level[6:11, 7:12] == 800) and np.all(level[:, -3:] == 800)
    interior = (x >= 2) & (x < 16) & (y >= 2) & (y < 15)
    interior[6:11, 7:12] = False
    np.testing.assert_array_equal(level[interior], sky[interior])


@pytest.mark.parametrize("policy", [pm.NOISE_POLICY_MASKED_LOCAL_V24, pm.NOISE_POLICY_MASKED_LOCAL_V25])
def test_observed_singleton_corner_preserves_native_zero_scatter(policy):
    y, x = np.mgrid[:337, :449]
    rng = np.random.default_rng(213)
    image = 1000 + 440 * np.exp(-((x - 0.7*y - 88) / 6)**2) + rng.normal(0, 6, x.shape)
    params = pm.SepBackgroundParams(noise_policy=policy)
    result = pm.estimate_spatial_background(image, params=params)
    assert result.refinement["effective_mesh_px"] == [16, 16]
    assert result.mesh_sigmas[-1, -1] == 0
    assert result.reasons == ("zero_empirical_scatter",)
    assert result.noise_status == "unresolved"
    # A single *axis* of length one does not prove zero scatter. An
    # excluded 1x1 tile is also different, since SEP interpolates it.
    image[-1, -1] = np.nan
    for frame in (image[:-1, :], image[:, :-1], image):
        result = pm.estimate_spatial_background(frame, params=params)
        assert result.noise_status == "measured"
        assert result.mesh_sigmas[-1, -1] > 0


def test_gap_interpolation_uses_observed_brackets_only():
    from ml.labels import ridge_continuum as rc

    data = np.arange(32, dtype=np.float32)[None] * 2 + 100
    excluded = np.zeros_like(data, dtype=bool)
    excluded[:, 6:18] = True
    y, x, values = rc._gap_estimates(np.where(excluded, np.nan, data), excluded, *np.where(excluded))
    np.testing.assert_array_equal(values.astype(data.dtype), data[y, x])
    assert x.size == 12
    excluded[:, 18] = excluded[:, 0] = True
    _, x, _ = rc._gap_estimates(data, excluded, *np.where(excluded))
    assert not x.size


def test_gap_stencil_preserves_measured_support_and_excluded_pixels():
    from ml.labels import ridge_continuum as rc

    y, x = np.mgrid[:377, :501]
    sky = 1000 + 440 * np.exp(-((x - 0.7*y - 88) / 6)**2) + 360 * np.exp(-((y + 0.4*x - 270) / 8)**2)
    image = (sky + np.random.default_rng(1021).normal(0, 6, sky.shape)).astype(np.float32)
    excluded = (abs(x - y - 60) <= 2) | (x == 347) | (x == 500)
    reference = rc.prepare(image, excluded, curvature=True)
    assert isinstance(reference, rc.Curvature)
    outputs = []
    for fill in (np.nan, 62000):
        data = np.where(excluded, np.float32(fill), image)
        fit = rc.prepare(data, excluded, curvature=True, bridge_gaps=True)
        assert fit.coarse.sigma == reference.coarse.sigma
        np.testing.assert_array_equal(fit.local, reference.local)
        assert fit.stencil_mask[:, -1].all()
        level = np.full_like(data, 1000)
        changed = fit.apply(level)
        assert changed == np.count_nonzero(level != 1000) > 0
        assert (level[excluded] == 1000).all()
        outputs.append(level)
    np.testing.assert_array_equal(*outputs)
    original = np.full_like(image, 1000)
    reference.apply(original)
    band = ((abs(x - y - 60) <= 12) | (abs(x - 347) <= 12)) & ~excluded & (sky > 1250)
    assert np.mean(abs(sky[band] - outputs[0][band])) < np.mean(abs(sky[band] - original[band])) / 2


def test_compact_peak_evidence_requires_two_observed_axes_across_strips():
    from ml.labels import ridge_continuum as rc

    # The peak lies at the first row of the second processing strip.
    sky = np.full((160, 32), 100, dtype=np.float32)
    sky[:, 16] = 500
    excluded = np.zeros_like(sky, dtype=bool)
    assert rc._point_mask(sky, excluded, 5) is None
    sky[132, 16] += 200
    y, x = np.mgrid[:160, :32]
    expected = (x - 16)**2 + (y - 132)**2 <= 16
    np.testing.assert_array_equal(rc._point_mask(sky, excluded, 5), expected)
    excluded[132, 18] = True
    assert rc._point_mask(sky, excluded, 5) is None


@pytest.mark.parametrize("row,col", [(180, 214), (50, 155)])
def test_compact_sky_fit_retains_peak_on_and_away_from_masked_crossing(row, col):
    from ml.labels import ridge_continuum as rc

    y, x = np.mgrid[:377, :501]
    sky = 1000 + 440 * np.exp(-((x - 0.7*y - 88) / 6)**2) + 360 * np.exp(-((y + 0.4*x - 270) / 8)**2)
    sky += np.random.default_rng(1021).normal(0, 6, sky.shape)
    star = 200 * np.exp(-((x - col)**2 + (y - row)**2) / 4)
    excluded = (abs(x - y - 60) <= 2) | (x == 347) | (x == 500)
    image = np.where(excluded, 62000, sky + star).astype(np.float32)
    original = image.copy()
    before = rc.prepare(image, excluded, curvature=True, bridge_gaps=True)
    after = rc.prepare(image, excluded, curvature=True, bridge_gaps=True, protect_points=True)
    assert before.coarse.sigma == after.coarse.sigma
    np.testing.assert_array_equal(before.local, after.local)
    np.testing.assert_array_equal(before.coarse.weights, after.coarse.weights)
    residuals = []
    for fit in (before, after):
        level = np.full_like(image, 1000)
        assert fit.apply(level) == np.count_nonzero(level != 1000)
        assert (level[excluded] == 1000).all()
        residuals.append(image[row, col] - level[row, col])
    np.testing.assert_array_equal(original, image)
    assert residuals[0] < 0.2 * star[row, col]
    assert 0.7 * star[row, col] < residuals[1] < 1.3 * star[row, col]
    # Without an extended ridge the star alone cannot activate a fit.
    assert rc.prepare((1000 + star).astype(np.float32), excluded, curvature=True,
                      bridge_gaps=True, protect_points=True) is None


def test_compact_profiles_remove_only_the_isolated_peak_from_the_working_sky():
    from ml.labels import ridge_continuum as rc

    values, kernels, norms = rc._profiles()
    assert values.shape == (63, 19, 19)
    assert kernels.shape == (63, 121) and (norms > 0).all()
    # A cubic sky has zero fourth differences. Fit an off-centre peak
    # without subtracting the gradient from the working plane.
    y, x = np.mgrid[-24:25, -24:25]
    sky = 980 + x + 2*y + 0.004*x**3
    scale = 0.25 * 3.5**2 / (2**(1 / 3.5) - 1)
    image = (sky + 260 * (1 + ((x - 0.5)**2 + y*y) / scale)**-3.5).astype(np.float32)
    original = image.copy()
    excluded = np.zeros_like(image, dtype=bool)
    peaks = np.zeros_like(excluded)
    peaks[24, 24] = True
    local = np.ones((12, 12))
    plane = np.full_like(image, 10)
    rc._fit_profiles(image, excluded, peaks, local, plane)
    inside = (abs(x) <= 9) & (abs(y) <= 9)
    np.testing.assert_allclose(plane[inside], sky[inside], atol=0.001, rtol=0)
    assert np.all(plane[~inside] == 10)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("problem", ["mask", "overlap", "edge", "flat", "poor_fit", "outside"])
def test_compact_profiles_retain_prior_working_plane_without_support(problem):
    from ml.labels import ridge_continuum as rc

    image = np.full((49, 49), 900, dtype=np.float32)
    image[15:34, 15:34] += 200 * rc._profiles()[0][31]
    excluded = np.zeros_like(image, dtype=bool)
    peaks = np.zeros_like(excluded)
    peaks[24, 24] = True
    local = np.ones((12, 12))
    if problem == "mask":
        excluded[24, 33] = True
    elif problem == "overlap":
        peaks[24, 42] = True
    elif problem == "edge":
        peaks[24, 24] = False
        peaks[8, 8] = True
    elif problem == "flat":
        image[:] = 900
    elif problem == "poor_fit":
        image[::2, ::2] += 800
        image[1::2, 1::2] -= 800
        image[19:22, 19:22] += 1200
    elif problem == "outside":
        local[:] = 0
    plane = np.full_like(image, 10)
    rc._fit_profiles(image, excluded, peaks, local, plane)
    assert np.all(plane == 10)


def test_weak_candidate_requires_a_better_profile_and_never_votes_on_continuation():
    from ml.labels import ridge_continuum as rc

    image = np.full((49, 49), 900, dtype=np.float32)
    image[15:34, 15:34] += 55 * rc._profiles()[0][31]
    excluded = np.zeros_like(image, dtype=bool)
    peaks = np.zeros_like(excluded)
    assert rc._point_mask(image, excluded, 5, peaks) is None
    strong = peaks.copy()
    points = rc._add_weak_peaks(image, excluded, 5, peaks, None)
    assert peaks[24, 24] and peaks.sum() == 1 and points.sum() == 49
    plane = image.copy()
    fitted = rc._fit_profiles(image, excluded, peaks, np.ones((12, 12)), plane, strong)
    assert fitted is None
    assert abs(plane[24, 24] - 900) < 0.001
    # This noisy profile passes the original criterion but supplies
    # insufficient evidence for the lower-significance proposal.
    noisy = image[15:34, 15:34] + np.random.default_rng(2).normal(0, 6, (19, 19))
    assert rc._profile_model(noisy) is not None
    assert rc._profile_model(noisy, weak=True) is None


@pytest.mark.parametrize("problem", ["mask", "strong_overlap", "weak_overlap"])
def test_weak_candidate_rejects_unsupported_or_overlapping_windows(problem):
    from ml.labels import ridge_continuum as rc

    image = np.full((64, 64), 900, dtype=np.float32)
    image[15:34, 15:34] += 55 * rc._profiles()[0][31]
    excluded = np.zeros_like(image, dtype=bool)
    peaks = np.zeros_like(excluded)
    if problem == "mask":
        excluded[24, 33] = True
    elif problem == "strong_overlap":
        peaks[24, 42] = True
    else:
        image[15:34, 33:52] += 55 * rc._profiles()[0][31]
    before = peaks.copy()
    assert rc._add_weak_peaks(image, excluded, 5, peaks, None) is None
    np.testing.assert_array_equal(peaks, before)


def test_recheck_only_uses_original_support_and_strong_model_changes(monkeypatch):
    from ml.labels import ridge_continuum as rc

    original = np.full((141, 151), 900, dtype=np.float32)
    fitted = np.zeros_like(original, dtype=bool)
    fitted[52:71, 52:71] = True
    plane = np.full_like(original, 100)
    plane[fitted] = 800
    valid = np.ones((35, 37), dtype=bool)
    valid[15, 15] = False
    local = np.zeros(valid.shape)
    local[14, 14] = 1
    local[20, 20] = 1/3

    def proposed(means, sigma):
        assert np.isnan(means[15, 15])
        assert means[14, 14] == 800
        # Detector-gap fills, disk repairs and weak fits cannot vote.
        assert means[34, 36] == 900 and means[19, 19] == 900
        return np.full_like(local, 2/3)

    monkeypatch.setattr(rc, "_continuation", proposed)
    result = rc._recheck_support(original, valid, plane, fitted, local, 5)
    assert result[14, 14] == 1 and result[20, 20] == 2/3
    assert result[26, 26] == 2/3 and result[27, 27] == 0
