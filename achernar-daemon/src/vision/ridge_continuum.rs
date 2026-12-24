//! Development-only smooth sky correction for masked_local_v2_3.
//! See ml/labels/ridge_continuum.py for the matching reference.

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

pub(super) fn config() -> serde_json::Value {
    serde_json::json!({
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
    })
}

pub(super) struct Continuum {
    nx: usize,
    ny: usize,
    means: Vec<f64>,
    weights: Vec<u8>,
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

impl Continuum {
    pub(super) fn prepare(frame: &LumaFrame, mask: &[u8]) -> Option<Self> {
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
        let mut protected = dilate(&dilate(&protected, nx), nx);
        if !spans(&means, &protected, nx, ny, sigma) || !coherent(&means, &protected, nx, ny, sigma)
        {
            return None;
        }
        let mut weights = vec![0u8; nx * ny];
        for radius in 3..PROTECT_BLOCKS + TAPER_BLOCKS {
            protected = dilate(&protected, nx);
            if radius >= PROTECT_BLOCKS {
                for (w, &hit) in weights.iter_mut().zip(&protected) {
                    *w += u8::from(!hit);
                }
            }
        }
        Some(Self {
            nx,
            ny,
            means,
            weights,
            sigma,
        })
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
