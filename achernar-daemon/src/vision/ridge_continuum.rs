//! Development-only smooth sky correction for experimental masked local policies.
//! See ml/labels/ridge_continuum.py for the matching reference.

use super::background_model::NoisePolicy;
use super::quality::LumaFrame;

const BLOCK: usize = 4;
const EDGE_SIGMA: usize = 8;
const STEP_SIGMA: usize = 4;
const PATCH_BLOCKS: usize = 12;
const MIN_COHERENCE: f64 = 0.9;
const MIN_PATCHES: usize = 3;
const PROTECT_BLOCKS: usize = 3;
const TAPER_BLOCKS: usize = 3;
const RESIDUAL_SIGMA: usize = 2;
// Median absolute difference with coefficients [+1,-1,-1,+1] on unit Gaussian noise.
const DIAGONAL_MAD: f64 = 1.3489795003921634;

pub(super) fn config(policy: NoisePolicy) -> serde_json::Value {
    let mut config = serde_json::json!({
        "rule": "smooth_residual_v3",
        "patch_blocks": PATCH_BLOCKS,
        "min_coherence": MIN_COHERENCE,
        "min_patches": MIN_PATCHES,
        "block_px": BLOCK,
        "edge_sigma": EDGE_SIGMA,
        "step_sigma": STEP_SIGMA,
        "protect_blocks": PROTECT_BLOCKS,
        "taper_blocks": TAPER_BLOCKS,
        "residual_sigma": RESIDUAL_SIGMA,
    });
    if policy.curvature() {
        config["rule"] = "curvature_residual_v2".into();
        config["curvature"] = serde_json::json!({
            "energy_floor_sigma": ENERGY_FLOOR_SIGMA, "local_taper_blocks": TAPER_BLOCKS,
            "tensor_radius_blocks": TENSOR_RADIUS, "min_coherence": CURVATURE_COHERENCE,
            "continuation_blocks": CONTINUATION_BLOCKS, "kernel": KERNEL,
            "center_min_fraction": 0.5, "axis_min_fraction": 0.25,
        });
    }
    if policy.bridge_gaps() {
        config["rule"] = "curvature_residual_v3".into();
        config["gap_interpolation"] = serde_json::json!({
            "rule": "bracketed_hermite_v1",
            "max_missing_samples": MAX_GAP,
            "reach_blocks": GAP_REACH,
            "weight_power": 6,
        });
    }
    if policy.protect_points() {
        config["rule"] = "curvature_residual_v4".into();
        config["compact_protection"] = serde_json::json!({
            "rule": "biaxial_fourth_difference_v1",
            "threshold_sigma": POINT_SIGMA, "step_px": POINT_STEP,
            "peak_radius_px": POINT_STEP, "footprint_radius_px": POINT_RADIUS,
        });
    }
    if policy.use_profiles() {
        config["rule"] = "curvature_residual_v5".into();
        config["profile"] = serde_json::json!({
            "rule": "isolated_moffat_fourth_projection_v1",
            "beta": PROFILE_BETA, "fwhm_px": PROFILE_WIDTHS, "offsets_px": PROFILE_OFFSETS,
            "radius_px": PROFILE_RADIUS, "min_projection": MIN_PROJECTION,
        });
    }
    if policy == NoisePolicy::MaskedLocalV28 {
        config["rule"] = "curvature_residual_v6".into();
        config["recheck"] = serde_json::json!({
            "rule": "observed_strong_profiles_preserve_edges_v1",
            "weak_sigma": WEAK_SIGMA, "weak_projection_above": WEAK_PROJECTION,
        });
    }
    config
}

pub(super) struct Continuum {
    nx: usize,
    ny: usize,
    means: Vec<f64>,
    weights: Vec<u8>,
    local: Vec<u8>,
    sigma: f64,
}

fn mean(data: &[f32], width: usize, start: usize) -> f64 {
    let mut sum = 0.0;
    for row in 0..BLOCK {
        let i = start + row * width;
        sum += data[i..i + BLOCK]
            .iter()
            .map(|&x| f64::from(x))
            .sum::<f64>();
    }
    sum / (BLOCK * BLOCK) as f64
}

fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (lo, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 0 {
        (lo.iter().copied().fold(f64::NEG_INFINITY, f64::max) + *mid) * 0.5
    } else {
        *mid
    }
}

/// Chebyshev distance to the nearest mask or sharp edge, capped at the
/// taper radius. The stencil is separable and independent of image size.
fn dilate(mask: &[bool], nx: usize) -> Vec<bool> {
    let mut rows = mask.to_vec();
    for i in nx..mask.len() {
        rows[i] |= mask[i - nx];
        rows[i - nx] |= mask[i];
    }
    let mut result = rows.clone();
    for (source, dest) in rows.chunks_exact(nx).zip(result.chunks_exact_mut(nx)) {
        for x in 1..nx {
            dest[x] |= source[x - 1];
            dest[x - 1] |= source[x];
        }
    }
    result
}

fn spans(means: &[f64], protected: &[bool], nx: usize, ny: usize, sigma: f64) -> bool {
    let (cols, rows) = (nx / BLOCK, ny / BLOCK);
    let mut levels = vec![f64::NAN; cols * rows];
    let mut gaps = vec![false; cols * rows];
    for (i, level) in levels.iter_mut().enumerate() {
        let start = ((i / cols) * nx + i % cols) * BLOCK;
        let mut samples = [0.0; BLOCK * BLOCK];
        let mut count = 0;
        let mut valid = 0;
        for row in 0..BLOCK {
            for col in 0..BLOCK {
                let j = start + row * nx + col;
                valid += usize::from(means[j].is_finite());
                if !protected[j] {
                    samples[count] = means[j];
                    count += 1;
                }
            }
        }
        // A detector gap interrupts the profile. Protected stellar edges
        // can interrupt the sky without breaking the profile.
        gaps[i] = valid < 4;
        // Upper median of the usable blocks in a 16 px cell.
        if count >= 4 {
            *level = *samples[..count]
                .select_nth_unstable_by(count / 2, f64::total_cmp)
                .1;
        }
    }
    let threshold = STEP_SIGMA as f64 * sigma;
    let majority = |lines: usize, length: usize, stride: usize, step: usize| {
        let mut peaks = 0;
        for line in 0..lines {
            let mut rising = false;
            for k in 1..length {
                let j = line * stride + k * step;
                if gaps[j] {
                    rising = false;
                }
                // Missing cells cannot count on either side of a step.
                let delta = levels[j] - levels[j - step];
                rising |= delta > threshold;
                if rising && delta < -threshold {
                    peaks += 1;
                    break;
                }
            }
        }
        peaks >= 3 && peaks > lines / 2
    };
    majority(rows, cols, cols, 1) || majority(cols, rows, 1, cols)
}

/// A broad star may have two strong flanks. Require aligned gradients
/// across several disjoint 48 px patches to distinguish extended ridges.
fn coherent(means: &[f64], protected: &[bool], nx: usize, ny: usize, sigma: f64) -> bool {
    let mut votes = 0;
    for py in 0..ny / PATCH_BLOCKS {
        for px in 0..nx / PATCH_BLOCKS {
            let (mut xx, mut yy, mut xy, mut steep) = (0.0, 0.0, 0.0, 0);
            for y in py * PATCH_BLOCKS..(py + 1) * PATCH_BLOCKS {
                for x in px * PATCH_BLOCKS..(px + 1) * PATCH_BLOCKS {
                    let i = y * nx + x;
                    // Central differences, one-sided only at frame boundaries.
                    let slope = |pos: usize, size: usize, stride: usize| {
                        let lo = usize::from(pos > 0);
                        let hi = usize::from(pos + 1 < size);
                        (means[i + hi * stride] - means[i - lo * stride]) / (hi + lo) as f64
                    };
                    let (dx, dy) = (slope(x, nx, 1), slope(y, ny, nx));
                    if !(means[i].is_finite() && dx.is_finite() && dy.is_finite()) {
                        continue;
                    }
                    // Include edges in the structure tensor, never in the steep count.
                    xx += dx * dx;
                    yy += dy * dy;
                    xy += dx * dy;
                    steep += usize::from(!protected[i] && dx * dx + dy * dy > sigma * sigma);
                }
            }
            let aligned = (xx - yy).powi(2) + 4.0 * xy * xy > (MIN_COHERENCE * (xx + yy)).powi(2);
            if aligned && 8 * steep >= PATCH_BLOCKS * PATCH_BLOCKS {
                votes += 1;
                if votes >= MIN_PATCHES {
                    return true;
                }
            }
        }
    }
    false
}

const TENSOR_RADIUS: usize = 6;
const ENERGY_FLOOR_SIGMA: usize = 2;
const CURVATURE_COHERENCE: f64 = 0.8;
const CONTINUATION_BLOCKS: usize = 8;
const KERNEL: [i32; 5] = [-3, 12, 17, 12, -3];

/// A narrow filament can trip the same fourth difference as a pupil rim.
/// Check whether its curvature gradients agree over a wider neighbourhood.
/// Center energy rejects windows that merely graze a distant stellar edge.
fn continuation(means: &[f64], nx: usize, ny: usize, sigma: f64) -> Vec<u8> {
    let laplacian: Vec<_> = (0..means.len())
        .map(|i| {
            let (x, y) = (i % nx, i / nx);
            let second = |p: usize, n: usize, s: usize| {
                means[i - usize::from(p > 0) * s] - 2.0 * means[i]
                    + means[i + usize::from(p + 1 < n) * s]
            };
            second(x, nx, 1) + second(y, ny, nx)
        })
        .collect();
    // Integral image of [dx², dy², dx dy]. Invalid stencils never vote.
    let stride = nx + 1;
    let mut sums = vec![[0.0; 3]; stride * (ny + 1)];
    for y in 0..ny {
        let mut row = [0.0; 3];
        for x in 0..nx {
            let i = y * nx + x;
            let slope = |p: usize, n: usize, s: usize| {
                let lo = usize::from(p > 0);
                let hi = usize::from(p + 1 < n);
                (laplacian[i + hi * s] - laplacian[i - lo * s]) / (lo + hi) as f64
            };
            let (dx, dy) = (slope(x, nx, 1), slope(y, ny, nx));
            if laplacian[i].is_finite() && dx.is_finite() && dy.is_finite() {
                row[0] += dx * dx;
                row[1] += dy * dy;
                row[2] += dx * dy;
            }
            let j = (y + 1) * stride + x + 1;
            for k in 0..3 {
                sums[j][k] = row[k] + sums[j - stride][k];
            }
        }
    }
    let mut aligned = vec![false; means.len()];
    let (mut rows, mut cols) = (vec![false; ny], vec![false; nx]);
    for (i, hit) in aligned.iter_mut().enumerate() {
        if !laplacian[i].is_finite() {
            continue;
        }
        let (x, y) = (i % nx, i / nx);
        let total = |r: usize, k: usize| {
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(nx));
            let (y0, y1) = (y.saturating_sub(r) * stride, (y + r + 1).min(ny) * stride);
            sums[y1 + x1][k] - sums[y0 + x1][k] - sums[y1 + x0][k] + sums[y0 + x0][k]
        };
        let a = total(TENSOR_RADIUS, 0);
        let b = total(TENSOR_RADIUS, 1);
        let c = total(TENSOR_RADIUS, 2);
        let energy = a + b;
        let center = total(1, 0) + total(1, 1);
        let area = ((2 * TENSOR_RADIUS + 1) * (2 * TENSOR_RADIUS + 1)) as f64;
        // Suppress noise-dominated directions and cancellation in flat windows.
        if energy > area * (ENERGY_FLOOR_SIGMA as f64 * sigma).powi(2)
            && 2.0 * center * area >= 9.0 * energy
            && (a - b).powi(2) + 4.0 * c * c >= (CURVATURE_COHERENCE * energy).powi(2)
        {
            *hit = true;
            rows[y] = true;
            cols[x] = true;
        }
    }
    let spans_axis = |axis: &[bool]| axis.iter().filter(|&&v| v).count() * 4 >= axis.len();
    if !spans_axis(&rows) && !spans_axis(&cols) {
        return Vec::new();
    }
    // Cross-fade back to the block model outside coherent curvature.
    let mut local = vec![0; means.len()];
    for radius in 1..=CONTINUATION_BLOCKS {
        aligned = dilate(&aligned, nx);
        if radius + TAPER_BLOCKS > CONTINUATION_BLOCKS {
            for (weight, &hit) in local.iter_mut().zip(&aligned) {
                *weight += u8::from(hit);
            }
        }
    }
    local
}

fn protection(means: &[f64], nx: usize, ny: usize, sigma: f64, local: &[u8]) -> Vec<bool> {
    // Fourth difference coefficients [1,-4,6,-4,1] have squared norm 70.
    let limit = EDGE_SIGMA as f64 * 70.0_f64.sqrt() * sigma / BLOCK as f64;
    let mut protected = vec![false; nx * ny];
    for (i, hit) in protected.iter_mut().enumerate() {
        let sharp = |s: usize| {
            let d = means[i - 2 * s] - 4.0 * means[i - s] + 6.0 * means[i] - 4.0 * means[i + s]
                + means[i + 2 * s];
            d.abs() > limit
        };
        let (x, y) = (i % nx, i / nx);
        *hit = !means[i].is_finite()
            || (x >= 2 && x + 2 < nx && sharp(1))
            || (y >= 2 && y + 2 < ny && sharp(nx));
    }
    for (i, &weight) in local.iter().enumerate() {
        if weight > 0 && means[i].is_finite() {
            protected[i] = false;
        }
    }
    dilate(&dilate(&protected, nx), nx)
}

fn taper(mut protected: Vec<bool>, nx: usize) -> Vec<u8> {
    let mut weights = vec![0u8; protected.len()];
    for radius in 3..PROTECT_BLOCKS + TAPER_BLOCKS {
        protected = dilate(&protected, nx);
        if radius >= PROTECT_BLOCKS {
            for (w, &hit) in weights.iter_mut().zip(&protected) {
                *w += u8::from(!hit);
            }
        }
    }
    weights
}

const MAX_GAP: usize = BLOCK * PROTECT_BLOCKS;
const GAP_REACH: usize = PROTECT_BLOCKS + TAPER_BLOCKS;

/// Estimate the missing sample from observations bracketing a short gap.
/// Four independent directions handle slanted gaps. The inverse sixth
/// power of chord length favors the nearest pair of observed endpoints.
fn gap_value(data: &[f32], mask: &[u8], width: usize, index: usize) -> Option<f32> {
    let (x, y) = (index % width, index / width);
    let height = data.len() / width;
    let sample = |dx: isize, dy: isize, d: usize| -> Option<f64> {
        let col = x.checked_add_signed(dx * d as isize)?;
        let row = y.checked_add_signed(dy * d as isize)?;
        if col >= width || row >= height || mask[row * width + col] != 0 {
            return None;
        }
        Some(f64::from(data[row * width + col]))
    };
    let anchor = |dx, dy| (1..=MAX_GAP).find_map(|d| sample(dx, dy, d).map(|v| (d, v)));
    let mut sum = 0.0;
    let mut norm = 0.0;
    for (dx, dy) in [(1, 0), (0, 1), (1, 1), (-1, 1)] {
        let (Some((l, a)), Some((r, b))) = (anchor(-dx, -dy), anchor(dx, dy)) else {
            continue;
        };
        if l + r > MAX_GAP + 1 {
            continue;
        }
        let span = (l + r) as f64;
        let t = l as f64 / span;
        let mut value = a + (b - a) * t;
        // Cubic Hermite with one-sided slopes, linear if either slope
        // is unavailable. No estimate may become another gap's anchor.
        if let (Some(left), Some(right)) = (sample(-dx, -dy, l + 1), sample(dx, dy, r + 1)) {
            let slope = (b - a) / span;
            value +=
                t * (1. - t) * span * ((1. - t) * (a - left - slope) + t * (slope - right + b));
        }
        let length2 = span * span * (dx * dx + dy * dy) as f64;
        let weight = 1. / length2.powi(3);
        sum += value * weight;
        norm += weight;
    }
    (norm > 0.).then(|| (sum / norm) as f32)
}

const POINT_STEP: usize = 2;
const POINT_RADIUS: usize = 2 * POINT_STEP;
const POINT_SIGMA: usize = 5;

/// Both axes must show a sharp peak, independently of any smooth ridge
/// that supplies only one large directional derivative. Return the sum
/// of the two fourth differences for non-maximum suppression.
fn point_response(data: &[f32], mask: &[u8], width: usize, x: usize, y: usize, limit: f64) -> f64 {
    if x < POINT_RADIUS
        || x + POINT_RADIUS >= width
        || y < POINT_RADIUS
        || y + POINT_RADIUS >= data.len() / width
    {
        return 0.;
    }
    let i = y * width + x;
    if mask[i] != 0 {
        return 0.;
    }
    let mut score = 0.;
    for step in [POINT_STEP, POINT_STEP * width] {
        if [i - 2 * step, i - step, i + step, i + 2 * step]
            .iter()
            .any(|&j| mask[j] != 0)
        {
            return 0.;
        }
        let value = 6. * f64::from(data[i])
            - 4. * (f64::from(data[i - step]) + f64::from(data[i + step]))
            + f64::from(data[i - 2 * step])
            + f64::from(data[i + 2 * step]);
        if value <= limit {
            return 0.;
        }
        score += value;
    }
    score
}

// Flags in a private stencil mask. Only DETECTOR denotes a real exclusion.
const DETECTOR: u8 = 1;
const DISK: u8 = 2;
const PEAK: u8 = 4;
fn point_mask(data: &[f32], mask: &[u8], width: usize, sigma: f64) -> Option<Vec<u8>> {
    let limit = POINT_SIGMA as f64 * 70f64.sqrt() * sigma;
    let mut selected = None;
    for y in POINT_RADIUS..(data.len() / width).saturating_sub(POINT_RADIUS) {
        for x in POINT_RADIUS..width.saturating_sub(POINT_RADIUS) {
            let response = |x, y| point_response(data, mask, width, x, y, limit);
            let score = response(x, y);
            if score == 0.
                || (y - POINT_STEP..=y + POINT_STEP)
                    .any(|j| (x - POINT_STEP..=x + POINT_STEP).any(|i| response(i, j) > score))
            {
                continue;
            }
            let footprint = selected
                .get_or_insert_with(|| mask.iter().map(|&m| u8::from(m != 0)).collect::<Vec<_>>());
            mark_disk(footprint, width, y * width + x);
        }
    }
    selected
}

const PROFILE_RADIUS: usize = 9;
const PROFILE_SIDE: usize = 2 * PROFILE_RADIUS + 1;
const RESPONSE_SIDE: usize = PROFILE_SIDE - 2 * POINT_RADIUS;
const PROFILE_BETA: f64 = 3.5;
const PROFILE_WIDTHS: [f64; 7] = [2., 2.5, 3., 3.5, 4., 4.5, 5.];
const PROFILE_OFFSETS: [f64; 3] = [-0.5, 0., 0.5];
const MIN_PROJECTION: f64 = 0.5;

struct Profile {
    values: [f64; PROFILE_SIDE * PROFILE_SIDE],
    response: [f64; RESPONSE_SIDE * RESPONSE_SIDE],
    norm: f64,
}

fn profile_response(
    values: &[f64; PROFILE_SIDE * PROFILE_SIDE],
) -> [f64; RESPONSE_SIDE * RESPONSE_SIDE] {
    std::array::from_fn(|k| {
        let i =
            (k / RESPONSE_SIDE + POINT_RADIUS) * PROFILE_SIDE + k % RESPONSE_SIDE + POINT_RADIUS;
        let fourth = |s: usize| {
            6. * values[i] - 4. * (values[i - s] + values[i + s])
                + values[i - 2 * s]
                + values[i + 2 * s]
        };
        fourth(POINT_STEP) + fourth(POINT_STEP * PROFILE_SIDE)
    })
}

/// 63 circular templates. Compare fourth differences so a locally cubic
/// sky cannot force the fitted amplitude. The normalized projection
/// gives the least squares gain times the unnormalized response norm.
fn profiles() -> &'static [Profile] {
    static BANK: std::sync::OnceLock<Vec<Profile>> = std::sync::OnceLock::new();
    BANK.get_or_init(|| {
        let mut bank = Vec::with_capacity(PROFILE_WIDTHS.len() * PROFILE_OFFSETS.len().pow(2));
        for dy in PROFILE_OFFSETS {
            for width in PROFILE_WIDTHS {
                let scale = 0.25 * width * width / (2f64.powf(1. / PROFILE_BETA) - 1.);
                for dx in PROFILE_OFFSETS {
                    let values = std::array::from_fn(|i| {
                        let x = (i % PROFILE_SIDE) as f64 - PROFILE_RADIUS as f64 - dx;
                        let y = (i / PROFILE_SIDE) as f64 - PROFILE_RADIUS as f64 - dy;
                        (1. + (x * x + y * y) / scale).powf(-PROFILE_BETA)
                    });
                    let mut response = profile_response(&values);
                    let norm = response.iter().map(|x| x * x).sum::<f64>().sqrt();
                    for r in &mut response {
                        *r /= norm;
                    }
                    bank.push(Profile {
                        values,
                        response,
                        norm,
                    });
                }
            }
        }
        bank
    })
}

const WEAK_SIGMA: usize = 3;
const WEAK_PROJECTION: f64 = 0.65;
const WEAK: u8 = 8;
const STRONG_MODEL: u8 = 16;

fn mark_disk(footprint: &mut [u8], width: usize, index: usize) {
    let (x, y) = (index % width, index / width);
    footprint[index] |= PEAK;
    for j in y - POINT_RADIUS..=y + POINT_RADIUS {
        for i in x - POINT_RADIUS..=x + POINT_RADIUS {
            if i.abs_diff(x).pow(2) + j.abs_diff(y).pow(2) <= POINT_RADIUS.pow(2) {
                footprint[j * width + i] |= DISK;
            }
        }
    }
}

/// A weak seed is a sky-model proposal only. Require a complete profile
/// match and disjoint support from the original peaks and from one another.
fn add_weak_peaks(
    data: &[f32],
    mask: &[u8],
    width: usize,
    sigma: f64,
    selected: &mut Option<Vec<u8>>,
) {
    let Some(mut proposed) = point_mask(
        data,
        mask,
        width,
        sigma * WEAK_SIGMA as f64 / POINT_SIGMA as f64,
    ) else {
        return;
    };
    for i in 0..proposed.len() {
        if proposed[i] & PEAK == 0 {
            continue;
        }
        let support = selected.as_deref().unwrap_or(mask);
        if support[i] & PEAK != 0 || best_profile(data, support, width, i, true).is_none() {
            proposed[i] &= !PEAK;
        }
    }
    for (i, &flag) in proposed.iter().enumerate() {
        if flag & PEAK != 0 && isolated(&proposed, width, i) {
            let footprint =
                selected.get_or_insert_with(|| mask.iter().map(|&m| u8::from(m != 0)).collect());
            mark_disk(footprint, width, i);
            footprint[i] |= WEAK;
        }
    }
}

fn isolated(footprint: &[u8], width: usize, index: usize) -> bool {
    let (x, y) = (index % width, index / width);
    let h = footprint.len() / width;
    let r = PROFILE_RADIUS;
    let left = x.saturating_sub(2 * r);
    let right = (x + 2 * r + 1).min(width);
    for row in y.saturating_sub(2 * r)..(y + 2 * r + 1).min(h) {
        for j in row * width + left..row * width + right {
            if j != index && footprint[j] & PEAK != 0 {
                return false;
            }
        }
    }
    true
}

fn best_profile(
    data: &[f32],
    footprint: &[u8],
    width: usize,
    index: usize,
    weak: bool,
) -> Option<(&'static Profile, f64)> {
    let (x, y) = (index % width, index / width);
    let h = data.len() / width;
    let r = PROFILE_RADIUS;
    if x < r || y < r || x + r >= width || y + r >= h || !isolated(footprint, width, index) {
        return None;
    }
    let start = index - r * width - r;
    let offset = |k: usize| start + (k / PROFILE_SIDE) * width + k % PROFILE_SIDE;
    let mut patch = [0.; PROFILE_SIDE * PROFILE_SIDE];
    for (k, value) in patch.iter_mut().enumerate() {
        let i = offset(k);
        if footprint[i] & DETECTOR != 0 {
            return None;
        }
        *value = f64::from(data[i]);
    }
    let observed = profile_response(&patch);
    let mut best = 0.;
    let mut model = None;
    for p in profiles() {
        let score = observed
            .iter()
            .zip(&p.response)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        if score > best {
            best = score;
            model = Some(p);
        }
    }
    let p = model?;
    let energy = observed.iter().map(|v| v * v).sum::<f64>();
    if (weak && best * best <= WEAK_PROJECTION.powi(2) * energy)
        || best * best < MIN_PROJECTION.powi(2) * energy
    {
        return None;
    }
    Some((p, best / p.norm))
}

/// Overlapping windows, missing support and poor strong-profile matches
/// retain disk interpolation. Only isolated strong fits can vote again.
fn fit_profile(data: &[f32], footprint: &mut [u8], width: usize, index: usize, plane: &mut [f32]) {
    let weak = footprint[index] & WEAK != 0;
    let Some((p, amplitude)) = best_profile(data, footprint, width, index, weak) else {
        return;
    };
    let start = index - PROFILE_RADIUS * width - PROFILE_RADIUS;
    for (k, value) in p.values.iter().enumerate() {
        let i = start + (k / PROFILE_SIDE) * width + k % PROFILE_SIDE;
        plane[i] = (f64::from(data[i]) - amplitude * value) as f32;
        if !weak {
            footprint[i] |= STRONG_MODEL;
        }
    }
}

impl Continuum {
    fn gap_support(&self) -> Vec<bool> {
        let mut near: Vec<_> = self.local.iter().map(|&v| v != 0).collect();
        for _ in 0..GAP_REACH {
            near = dilate(&near, self.nx);
        }
        near
    }

    /// Repeat the directional test on originally supported blocks only.
    /// Apart from subtracting fitted strong sources, use observed pixels:
    /// neither detector repairs nor weak proposals supply tensor evidence.
    fn recheck_support(&mut self, frame: &LumaFrame, plane: &[f32], flags: &[u8], near: &[bool]) {
        let width = frame.width;
        let mut observed = vec![f64::NAN; self.means.len()];
        'block: for (i, value) in observed.iter_mut().enumerate() {
            let start = ((i / self.nx) * width + i % self.nx) * BLOCK;
            let mut sum = 0.;
            for row in 0..BLOCK {
                let j = start + row * width;
                let mut line = 0.;
                for k in j..j + BLOCK {
                    if flags[k] & DETECTOR != 0 {
                        continue 'block;
                    }
                    line += f64::from(if flags[k] & STRONG_MODEL != 0 {
                        plane[k]
                    } else {
                        frame.pixels[k]
                    });
                }
                sum += line;
            }
            *value = sum / (BLOCK * BLOCK) as f64;
        }
        let revised = continuation(&observed, self.nx, self.ny, self.sigma);
        let mut changed = false;
        for (i, value) in revised.into_iter().enumerate() {
            if near[i] && value > self.local[i] {
                self.local[i] = value;
                changed = true;
            }
        }
        if changed {
            // Still use the original edge evidence before point protection.
            let protected = protection(&self.means, self.nx, self.ny, self.sigma, &self.local);
            self.weights = taper(protected, self.nx);
        }
    }

    /// Estimate stencil sky within compact peaks. Recheck continuation
    /// only in the opt-in policy after accepted strong profile fits.
    fn protect_points(
        &mut self,
        frame: &LumaFrame,
        mask: &[u8],
        workspace: &mut Option<(Vec<f32>, Vec<u8>)>,
        policy: NoisePolicy,
    ) {
        let width = frame.width;
        let mut selected = point_mask(&frame.pixels, mask, width, self.sigma);
        if policy == NoisePolicy::MaskedLocalV28 {
            add_weak_peaks(&frame.pixels, mask, width, self.sigma, &mut selected);
        }
        let Some(mut footprint) = selected else {
            return;
        };
        let near = self.gap_support();
        for (i, &flag) in footprint.iter().enumerate() {
            if flag & DISK == 0 {
                continue;
            }
            let x = (i % width / BLOCK).min(self.nx - 1);
            let y = (i / width / BLOCK).min(self.ny - 1);
            if !near[y * self.nx + x] {
                continue;
            }
            if let Some(value) = gap_value(&frame.pixels, &footprint, width, i) {
                let (plane, _) =
                    workspace.get_or_insert_with(|| (frame.pixels.clone(), mask.to_vec()));
                plane[i] = value;
            }
        }
        if let Some((plane, _)) = workspace {
            if policy.use_profiles() {
                for i in 0..footprint.len() {
                    let flag = footprint[i];
                    if flag & PEAK != 0 && near[(i / width / BLOCK) * self.nx + i % width / BLOCK] {
                        fit_profile(&frame.pixels, &mut footprint, width, i, plane);
                    }
                }
            }
            if policy == NoisePolicy::MaskedLocalV28
                && footprint.iter().any(|f| f & STRONG_MODEL != 0)
            {
                self.recheck_support(frame, plane, &footprint, &near);
            }
            for (i, value) in self.means.iter_mut().enumerate() {
                if value.is_finite() {
                    let start = ((i / self.nx) * width + i % self.nx) * BLOCK;
                    *value = mean(plane, width, start);
                }
            }
        }
    }

    /// The interpolated workspace is private to the already selected
    /// correction. Keep the detector mask on SEP, output and focus crops.
    fn gap_workspace(&mut self, frame: &LumaFrame, mask: &[u8]) -> Option<(Vec<f32>, Vec<u8>)> {
        if !mask.iter().any(|&m| m != 0) {
            return None;
        }
        let width = frame.width;
        let near = self.gap_support();
        let mut workspace = None;
        for (i, &m) in mask.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let x = (i % width / BLOCK).min(self.nx - 1);
            let y = (i / width / BLOCK).min(self.ny - 1);
            if !near[y * self.nx + x] {
                continue;
            }
            if let Some(value) = gap_value(&frame.pixels, mask, width, i) {
                let (plane, missing) =
                    workspace.get_or_insert_with(|| (frame.pixels.clone(), mask.to_vec()));
                plane[i] = value;
                missing[i] = 0;
            }
        }
        let (plane, missing) = workspace?;
        for (i, value) in self.means.iter_mut().enumerate() {
            if value.is_finite() {
                continue;
            }
            let start = ((i / self.nx) * width + i % self.nx) * BLOCK;
            if (0..BLOCK).all(|row| {
                let j = start + row * width;
                missing[j..j + BLOCK].iter().all(|&m| m == 0)
            }) {
                *value = mean(&plane, width, start);
            }
        }
        let protected = protection(&self.means, self.nx, self.ny, self.sigma, &self.local);
        self.weights = taper(protected, self.nx);
        Some((plane, missing))
    }

    pub(super) fn prepare(frame: &LumaFrame, mask: &[u8], curvature: bool) -> Option<Self> {
        let (width, height) = (frame.width, frame.height);
        let (nx, ny) = (width / BLOCK, height / BLOCK);
        if nx.min(ny) < 3 * BLOCK {
            return None;
        }
        let mut means = vec![f64::NAN; nx * ny];
        let mut differences = Vec::with_capacity(nx * ny * 4);
        let data = &frame.pixels;
        for (i, value) in means.iter_mut().enumerate() {
            let start = ((i / nx) * width + i % nx) * BLOCK;
            if (0..BLOCK).any(|row| {
                let j = start + row * width;
                mask[j..j + BLOCK].iter().any(|&m| m != 0)
            }) {
                continue;
            }
            *value = mean(data, width, start);
            // A 2x2 mixed difference cancels constant and linear gradients.
            for row in (0..BLOCK).step_by(2) {
                for col in (0..BLOCK).step_by(2) {
                    let j = start + row * width + col;
                    differences.push(
                        (f64::from(data[j]) + f64::from(data[j + width + 1])
                            - f64::from(data[j + width])
                            - f64::from(data[j + 1]))
                        .abs(),
                    );
                }
            }
        }
        if differences.len() * 2 < nx * ny * 4 {
            return None;
        }
        let sigma = median(&mut differences) / DIAGONAL_MAD;
        drop(differences);
        if !sigma.is_finite() || sigma <= 0.0 {
            return None;
        }
        let local = if curvature {
            continuation(&means, nx, ny, sigma)
        } else {
            Vec::new()
        };
        let protected = protection(&means, nx, ny, sigma, &local);
        if !spans(&means, &protected, nx, ny, sigma) || !coherent(&means, &protected, nx, ny, sigma)
        {
            return None;
        }
        let weights = taper(protected, nx);
        Some(Self {
            nx,
            ny,
            means,
            weights,
            local,
            sigma,
        })
    }

    /// Apply a separable five-sample quadratic fit to the residual, keeping
    /// one stencil of rows in memory. Read every source row before updating it.
    pub(super) fn apply_curvature(
        mut self,
        level: &mut [f32],
        frame: &LumaFrame,
        mask: &[u8],
        policy: NoisePolicy,
    ) -> u64 {
        let (width, height) = (frame.width, frame.height);
        if self.local.is_empty() {
            return self.apply(level, width, mask);
        }
        let mut workspace = if policy.bridge_gaps() {
            self.gap_workspace(frame, mask)
        } else {
            None
        };
        if policy.protect_points() {
            self.protect_points(frame, mask, &mut workspace, policy);
        }
        let (plane, missing) = workspace
            .as_ref()
            .map(|(p, m)| (p.as_slice(), m.as_slice()))
            .unwrap_or((&frame.pixels, mask));
        let scale = RESIDUAL_SIGMA as f64 * self.sigma;
        let (nx, ny) = (self.nx, self.ny);
        let local = std::mem::take(&mut self.local);
        let weights = self.weights.clone();
        let mut coarse = level.to_vec();
        self.apply(&mut coarse, width, mask);
        let mut rows = vec![0.0; 5 * width];
        let mut changed = 0;
        for y in 0..height {
            // At y=0 prepare the first three rows. At the bottom, clamp
            // references to the final row instead of reading it twice.
            let first = if y == 0 { 0 } else { y + 2 };
            for j in first..(y + 3).min(height) {
                for x in 0..width {
                    let mut sum = 0.0;
                    for (k, weight) in KERNEL.iter().enumerate() {
                        let i = j * width + (x + k).saturating_sub(2).min(width - 1);
                        if missing[i] != 0 {
                            sum = f64::NAN;
                            break;
                        }
                        sum += f64::from(*weight) * (f64::from(plane[i]) - f64::from(level[i]));
                    }
                    rows[(j % 5) * width + x] = sum / 35.0;
                }
            }
            let base = (y / BLOCK).min(ny - 1) * nx;
            for x in 0..width {
                let idx = base + (x / BLOCK).min(nx - 1);
                let weight = weights[idx];
                if weight == 0 || mask[y * width + x] != 0 {
                    continue;
                }
                let mut sky = 0.0;
                for (k, coef) in KERNEL.iter().enumerate() {
                    let j = (y + k).saturating_sub(2).min(height - 1);
                    sky += f64::from(*coef) * rows[(j % 5) * width + x];
                }
                if !sky.is_finite() {
                    sky = 0.0;
                }
                sky /= 35.0;
                let w = f64::from(weight) / TAPER_BLOCKS as f64;
                let correction = sky * (sky.abs() / scale - 1.0).clamp(0.0, 1.0) * w;
                let cell = &mut level[y * width + x];
                let fine = (f64::from(*cell) + correction) as f32;
                let alpha = f64::from(local[idx]) / TAPER_BLOCKS as f64;
                let base_value = f64::from(coarse[y * width + x]);
                let updated = (base_value + alpha * (f64::from(fine) - base_value)) as f32;
                if updated != *cell {
                    *cell = updated;
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Add a significant smooth residual to the level in place. The SEP
    /// noise, masks, scalar statistics and fitted mesh plane stay intact.
    pub(super) fn apply(mut self, level: &mut [f32], width: usize, mask: &[u8]) -> u64 {
        let Self {
            nx,
            ny,
            ref mut means,
            weights,
            sigma,
            ..
        } = self;
        for (i, value) in means.iter_mut().enumerate() {
            let start = ((i / nx) * width + i % nx) * BLOCK;
            if value.is_finite() {
                *value -= mean(level, width, start);
            } else {
                *value = 0.0;
            }
        }
        // Interpolate between block centres, extrapolating partial borders.
        let axis = |coord: usize, nodes: usize| {
            let t = (coord as f64 - (BLOCK - 1) as f64 * 0.5) / BLOCK as f64;
            let i = (t.floor() as usize).min(nodes - 2);
            (i, t - i as f64)
        };
        let scale = RESIDUAL_SIGMA as f64 * sigma;
        let mut count = 0;
        for (row, pixels) in level.chunks_exact_mut(width).enumerate() {
            let (y, v) = axis(row, ny);
            let base = (row / BLOCK).min(ny - 1) * nx;
            for (col, value) in pixels.iter_mut().enumerate() {
                let w = weights[base + (col / BLOCK).min(nx - 1)];
                // Even a trailing partial block can contain masked pixels.
                if w == 0 || mask[row * width + col] != 0 {
                    continue;
                }
                let (x, u) = axis(col, nx);
                let j = y * nx + x;
                let top = (1.0 - u) * means[j] + u * means[j + 1];
                let bottom = (1.0 - u) * means[j + nx] + u * means[j + nx + 1];
                let sky = (1.0 - v) * top + v * bottom;
                let weight = f64::from(w) / TAPER_BLOCKS as f64;
                let correction = sky * (sky.abs() / scale - 1.0).clamp(0.0, 1.0) * weight;
                let updated = (f64::from(*value) + correction) as f32;
                if updated != *value {
                    *value = updated;
                    count += 1;
                }
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_candidates_must_fit_an_observed_profile_and_cannot_vote() {
        let width = 49;
        let center = 24 * width + 24;
        let mut data = vec![900.; width * width];
        let mut mask = vec![0u8; data.len()];
        for (k, value) in profiles()[31].values.iter().enumerate() {
            data[(15 + k / PROFILE_SIDE) * width + 15 + k % PROFILE_SIDE] += (55. * value) as f32;
        }
        assert!(point_mask(&data, &mask, width, 5.).is_none());
        let mut selected = None;
        add_weak_peaks(&data, &mask, width, 5., &mut selected);
        let mut flags = selected.unwrap();
        assert_eq!(flags[center], PEAK | DISK | WEAK);
        let mut plane = data.clone();
        fit_profile(&data, &mut flags, width, center, &mut plane);
        assert!((plane[center] - 900.).abs() < 0.001);
        assert!(flags.iter().all(|&f| f & STRONG_MODEL == 0));
        mask[center + PROFILE_RADIUS] = 1;
        let mut excluded = None;
        add_weak_peaks(&data, &mask, width, 5., &mut excluded);
        assert!(excluded.is_none());
        mask.fill(0);
        let mut prior = Some(mask.clone());
        prior.as_mut().unwrap()[center + 2 * PROFILE_RADIUS] = PEAK | DISK;
        add_weak_peaks(&data, &mask, width, 5., &mut prior);
        assert_eq!(prior.unwrap()[center], 0);
    }

    #[test]
    fn profiles_require_complete_isolated_support() {
        assert_eq!(profiles().len(), 63);
        let side = 49;
        let center = side * 24 + 24;
        let mut data = vec![900f32; side * side];
        let model = &profiles()[31];
        for k in 0..model.values.len() {
            data[(15 + k / PROFILE_SIDE) * side + 15 + k % PROFILE_SIDE] +=
                (250. * model.values[k]) as f32;
        }
        let mut footprint = vec![0; data.len()];
        footprint[center] = PEAK | DISK;
        let mut plane = vec![10f32; data.len()];
        for (index, flag) in [
            (center + PROFILE_RADIUS, DETECTOR),
            (center + 2 * PROFILE_RADIUS, PEAK),
        ] {
            footprint[index] = flag;
            fit_profile(&data, &mut footprint, side, center, &mut plane);
            assert!(plane.iter().all(|&v| v == 10.));
            footprint[index] = 0;
        }
        fit_profile(
            &vec![900.; data.len()],
            &mut footprint,
            side,
            center,
            &mut plane,
        );
        assert!(plane.iter().all(|&v| v == 10.));
        fit_profile(&data, &mut footprint, side, center, &mut plane);
        assert!((plane[center] - 900.).abs() < 0.001);
        assert_eq!(plane[center + PROFILE_RADIUS + 1], 10.);
    }

    #[test]
    fn compact_point_needs_both_axes_and_original_support() {
        let mut pixels = vec![100f32; 32 * 32];
        let mut mask = vec![0u8; pixels.len()];
        for y in 0..32 {
            pixels[y * 32 + 16] = 500.;
        }
        assert!(point_mask(&pixels, &mask, 32, 5.).is_none());
        let center = 16 * 32 + 16;
        pixels[center] += 200.;
        let footprint = point_mask(&pixels, &mask, 32, 5.).unwrap();
        assert_eq!(footprint[center], DISK | PEAK);
        assert_eq!(footprint.iter().filter(|&&m| m & DISK != 0).count(), 49);
        mask[center + POINT_STEP] = 1;
        assert!(point_mask(&pixels, &mask, 32, 5.).is_none());
    }

    #[test]
    fn gap_estimates_use_observed_endpoints_and_stop_at_the_boundary() {
        let mut data: Vec<_> = (0..32).map(|i| 100.0 + 2.0 * i as f32).collect();
        let mut mask = vec![0; data.len()];
        data[6..18].fill(f32::NAN);
        mask[6..18].fill(1);
        for i in 6..18 {
            assert_eq!(gap_value(&data, &mask, 32, i), Some(100. + 2. * i as f32));
        }
        mask[18] = 1;
        assert_eq!(gap_value(&data, &mask, 32, 9), None);
        mask[0] = 1;
        assert_eq!(gap_value(&data, &mask, 32, 0), None);
    }

    #[test]
    fn curvature_requires_supported_energy() {
        let center: Vec<_> = (0..64 * 64)
            .map(|i| {
                let x = (i % 64) as f64 - 31.;
                let y = (i / 64) as f64 - 31.;
                500. * (-(x * x + y * y) / 3.24).exp()
            })
            .collect();
        assert!(continuation(&center, 64, 64, 1.).is_empty());
        let stripe: Vec<_> = center.chunks_exact(64).nth(31).unwrap().repeat(64);
        let weights = continuation(&stripe, 64, 64, 1.);
        assert_eq!(weights[31], TAPER_BLOCKS as u8);
        assert_eq!(weights[0], 0);
    }

    #[test]
    fn curvature_keeps_quadratics_and_skips_excluded_stencils() {
        let (width, height) = (19, 17);
        let mut pixels: Vec<f32> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                (900 + x * x + 2 * y * y + x * y) as f32
            })
            .collect();
        let mut mask = vec![0; width * height];
        mask[8 * width + 9] = 1;
        for row in mask.chunks_exact_mut(width) {
            row[width - 1] = 1;
        }
        for (value, &m) in pixels.iter_mut().zip(&mask) {
            if m != 0 {
                *value = f32::NAN;
            }
        }
        let frame = LumaFrame {
            width,
            height,
            pixels,
            max_adu: 65535.,
            saturation_adu: None,
            masks: Default::default(),
            analysis_descriptor: None,
        };
        let mut level = vec![800.; width * height];
        let correction = Continuum {
            nx: 4,
            ny: 4,
            means: vec![0.; 16],
            weights: vec![TAPER_BLOCKS as u8; 16],
            local: vec![TAPER_BLOCKS as u8; 16],
            sigma: 1.,
        };
        let changed =
            correction.apply_curvature(&mut level, &frame, &mask, NoisePolicy::MaskedLocalV24);
        assert_eq!(
            changed as usize,
            level.iter().filter(|&&v| v != 800.).count()
        );
        for (i, &value) in level.iter().enumerate() {
            let (x, y) = (i % width, i / width);
            if x >= width - 3 || ((7..=11).contains(&x) && (6..=10).contains(&y)) {
                assert_eq!(value, 800.);
            } else if x >= 2 && (2..height - 2).contains(&y) {
                assert_eq!(value, frame.pixels[i]);
            }
        }
    }

    #[test]
    fn aligned_gradients_need_independent_unmasked_patches() {
        let (nx, ny) = (3 * PATCH_BLOCKS, PATCH_BLOCKS);
        let mut means: Vec<_> = (0..nx * ny).map(|i| (i % nx) as f64).collect();
        let protected = vec![false; nx * ny];
        assert!(coherent(&means, &protected, nx, ny, 0.5));
        for row in means.chunks_exact_mut(nx) {
            row[..PATCH_BLOCKS].fill(f64::NAN);
        }
        assert!(!coherent(&means, &protected, nx, ny, 0.5));
    }

    #[test]
    fn detector_gap_separates_two_unrelated_steps() {
        let (nx, ny) = (28, 16);
        let mut means = vec![0.0; nx * ny];
        for row in means.chunks_exact_mut(nx) {
            row[8..20].fill(100.0);
        }
        let protected = vec![false; nx * ny];
        assert!(spans(&means, &protected, nx, ny, 1.0));
        for row in means.chunks_exact_mut(nx) {
            row[12..16].fill(f64::NAN);
        }
        let detector: Vec<_> = means.iter().map(|x| !x.is_finite()).collect();
        assert!(!spans(&means, &detector, nx, ny, 1.0));
    }

    #[test]
    fn count_only_stored_changes_outside_mask_including_partial_borders() {
        let (width, height) = (19, 17);
        let mut mask = vec![0; width * height];
        for row in mask.chunks_exact_mut(width) {
            row[width - 1] = 1;
        }
        mask[(height - 1) * width..].fill(1);
        let mut level = vec![900.0; width * height];
        let apply = |background: f64, sigma: f64, level: &mut [f32]| {
            Continuum {
                nx: 4,
                ny: 4,
                means: vec![background; 16],
                weights: vec![TAPER_BLOCKS as u8; 16],
                local: vec![TAPER_BLOCKS as u8; 16],
                sigma,
            }
            .apply(level, width, &mask)
        };
        assert_eq!(apply(900.000001, 1e-8, &mut level), 0);
        assert_eq!(
            apply(1000.0, 1.0, &mut level),
            ((width - 1) * (height - 1)) as u64
        );
        for (value, m) in level.iter().zip(mask) {
            assert_eq!(*value, if m == 0 { 1000.0 } else { 900.0 });
        }
    }
}
