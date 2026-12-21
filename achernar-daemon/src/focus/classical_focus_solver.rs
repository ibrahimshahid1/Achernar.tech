//! Classical focus solver — Section 7.3.4.
//! HFD/HFR computation + hyperbola/parabola/V-curve fitting.

use serde::{Deserialize, Serialize};

/// Result of a classical curve fit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurveFitResult {
    pub optimal_position: f64,
    pub predicted_hfr: f64,
    pub r_squared: f64,
    pub coefficients: Vec<f64>,
    pub method: CurveFitMethod,
    /// Conditional on this fitted model, using distinct sweep-position medians.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_interval: Option<FocusPositionInterval>,
}

/// An approximate confidence interval for the fitted optimum in motor steps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FocusPositionInterval {
    pub level: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum CurveFitMethod {
    Parabola,
    VCurve,
    Hyperbola,
}

/// The sky an HFR measurement subtracts, chosen by the caller.
#[derive(Debug, Clone, Copy)]
pub enum CropSky<'a> {
    /// One level and noise scale for the whole crop (input units).
    Uniform { level: f64, sigma: f64 },
    /// Per-pixel background and noise, row-major like the crop (for example
    /// a parent-frame spatial map evaluated over the crop).
    PerPixel { level: &'a [f32], sigma: &'a [f32] },
}

impl CropSky<'_> {
    fn level_at(&self, index: usize) -> f64 {
        match self {
            CropSky::Uniform { level, .. } => *level,
            CropSky::PerPixel { level, .. } => level[index] as f64,
        }
    }
}

/// Classical focus metric solver using HFD/HFR.
pub struct ClassicalFocusSolver;

impl ClassicalFocusSolver {
    /// Compute HFR (Half-Flux Radius, px) from a star image crop, using the
    /// legacy crop sky ([`Self::legacy_crop_sky`]: nearest-rank median and
    /// upper-middle MAD x 1.4826 of the whole crop).
    ///
    /// This is the legacy convenience entry point. Callers that hold a better
    /// background (a parent-frame spatial map) must use
    /// [`Self::compute_hfr_with_sky`] so this crop median never silently
    /// replaces it (audit BGE-13).
    pub fn compute_hfr(image_data: &[f32], width: usize, height: usize) -> f64 {
        if width == 0 || height == 0 || image_data.len() != width * height {
            return f64::NAN;
        }
        let (level, sigma) = Self::legacy_crop_sky(image_data);
        Self::compute_hfr_with_sky(
            image_data,
            width,
            height,
            &CropSky::Uniform { level, sigma },
        )
    }

    /// The legacy crop sky: `(median, 1.4826*MAD)` of the finite crop pixels,
    /// with the nearest-rank median and the upper-middle absolute deviation.
    /// Not numerically identical to `quality::local_sky_stats` on even-sized
    /// crops (mean of the two middle values there).
    pub fn legacy_crop_sky(image_data: &[f32]) -> (f64, f64) {
        let background = percentile(image_data, 0.5) as f64;
        (background, robust_sigma(image_data, background))
    }

    /// Compute HFR (Half-Flux Radius, px) from a star crop and the sky chosen
    /// by the caller.
    ///
    /// Two properties this guarantees (matching the corrected Python labeler in
    /// `ml/labels/psf_measure.py`, and unlike the previous implementation):
    ///
    /// * **No noise pedestal.** The sky-subtracted flux is integrated *without*
    ///   clipping negatives to zero, so background noise cancels in the mean. The
    ///   old `(pixel - sky).max(0.0)` rectified every positive noise excursion
    ///   into a pedestal that inflated HFR with the noise level.
    /// * **Bounded aperture.** Integration is limited to a radius adapted to the
    ///   star (~4x an initial estimate), so a larger crop cannot accumulate more
    ///   noise-only annuli into the total.
    ///
    /// The sky's noise scale only sets the 3-sigma core used to *locate* the
    /// centroid. Returns `NaN` when no positive stellar flux is present, when a
    /// per-pixel sky does not match the crop, or when a per-pixel noise value
    /// is not positive (an unresolved noise scale is not replaced here).
    pub fn compute_hfr_with_sky(
        image_data: &[f32],
        width: usize,
        height: usize,
        sky: &CropSky<'_>,
    ) -> f64 {
        let n = width * height;
        if width == 0 || height == 0 || image_data.len() != n {
            return f64::NAN;
        }
        if let CropSky::PerPixel { level, sigma } = sky {
            if level.len() != n
                || sigma.len() != n
                || sigma
                    .iter()
                    .any(|value| !(value.is_finite() && *value > 0.0))
            {
                return f64::NAN;
            }
        }

        // Centroid from the thresholded core only. Clipping is fine for
        // *locating* the star; the bug was clipping when *integrating* its flux.
        let mut core_total = 0.0_f64;
        let mut x_weighted = 0.0_f64;
        let mut y_weighted = 0.0_f64;
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let core = match sky {
                    // Legacy: the 1e-6 floor keeps a zero-scatter crop from
                    // dividing the core at exactly the sky level.
                    CropSky::Uniform { level, sigma } => {
                        (image_data[index] as f64 - level - 3.0 * sigma.max(1e-6)).max(0.0)
                    }
                    CropSky::PerPixel { level, sigma } => {
                        (image_data[index] as f64 - level[index] as f64 - 3.0 * sigma[index] as f64)
                            .max(0.0)
                    }
                };
                if core > 0.0 {
                    core_total += core;
                    x_weighted += x as f64 * core;
                    y_weighted += y as f64 * core;
                }
            }
        }
        if core_total <= f64::EPSILON {
            return f64::NAN;
        }
        let cx = x_weighted / core_total;
        let cy = y_weighted / core_total;

        // (radius, UNCLIPPED residual) for every pixel, sorted by radius.
        let mut radial: Vec<(f64, f64)> = Vec::with_capacity(image_data.len());
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let resid = image_data[index] as f64 - sky.level_at(index);
                radial.push(((dx * dx + dy * dy).sqrt(), resid));
            }
        }
        radial.sort_by(|a, b| a.0.total_cmp(&b.0));

        let hard_cap = (width.min(height) as f64) / 2.0 - 1.0;
        // Pass 1: rough HFR within a modest cap. Pass 2: bound the aperture to
        // ~4x that estimate so noise-only outer annuli stay out of the integral.
        let est = match cog_half_radius(&radial, hard_cap.min(20.0)) {
            Some((hfr, total)) if total > 0.0 => hfr,
            _ => return f64::NAN,
        };
        let aperture = (4.0 * est).max(6.0).min(hard_cap);
        match cog_half_radius(&radial, aperture) {
            Some((hfr, _)) => hfr,
            None => f64::NAN,
        }
    }

    /// Compute HFD (Half-Flux Diameter) from a star image crop.
    pub fn compute_hfd(image_data: &[f32], width: usize, height: usize) -> f64 {
        Self::compute_hfr(image_data, width, height) * 2.0
    }

    /// Fit a parabola to position-HFR samples and find the minimum.
    pub fn fit_parabola(positions: &[i32], hfr_values: &[f64]) -> Option<CurveFitResult> {
        if positions.len() != hfr_values.len() || positions.len() < 3 {
            return None;
        }

        let samples: Vec<(f64, f64)> = positions
            .iter()
            .zip(hfr_values.iter())
            .filter_map(|(x, y)| y.is_finite().then_some((*x as f64, *y)))
            .collect();
        if samples.len() < 3 {
            return None;
        }

        let origin = samples.iter().map(|(x, _)| *x).sum::<f64>() / samples.len() as f64;
        let mut sx = 0.0;
        let mut sx2 = 0.0;
        let mut sx3 = 0.0;
        let mut sx4 = 0.0;
        let mut sy = 0.0;
        let mut sxy = 0.0;
        let mut sx2y = 0.0;

        for (position, hfr) in &samples {
            let x = *position - origin;
            let x2 = x * x;
            sx += x;
            sx2 += x2;
            sx3 += x2 * x;
            sx4 += x2 * x2;
            sy += hfr;
            sxy += x * hfr;
            sx2y += x2 * hfr;
        }

        let n = samples.len() as f64;
        let [a, b, c] = solve_3x3(
            [[sx4, sx3, sx2], [sx3, sx2, sx], [sx2, sx, n]],
            [sx2y, sxy, sy],
        )?;

        if !a.is_finite() || a <= 0.0 {
            return None;
        }

        let optimal_position = origin - b / (2.0 * a);
        let min_position = samples
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::INFINITY, f64::min);
        let max_position = samples
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::NEG_INFINITY, f64::max);
        if optimal_position <= min_position
            || optimal_position >= max_position
            || !has_two_sided_support(&samples, optimal_position)
        {
            return None;
        }

        let predicted_hfr =
            a * (optimal_position - origin).powi(2) + b * (optimal_position - origin) + c;
        let mean_y = sy / n;
        let ss_tot = samples
            .iter()
            .map(|(_, y)| (y - mean_y).powi(2))
            .sum::<f64>();
        let ss_res = samples
            .iter()
            .map(|(position, y)| {
                let x = *position - origin;
                let predicted = a * x * x + b * x + c;
                (y - predicted).powi(2)
            })
            .sum::<f64>();
        let r_squared = if ss_tot <= f64::EPSILON {
            1.0
        } else {
            (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
        };

        Some(CurveFitResult {
            optimal_position,
            predicted_hfr,
            r_squared,
            coefficients: vec![a, b, c, origin],
            method: CurveFitMethod::Parabola,
            position_interval: parabola_position_interval(
                &samples,
                origin,
                a,
                optimal_position,
                ss_res,
                (min_position, max_position),
            ),
        })
    }

    /// Fit a V-curve (two linear segments) to position-HFR samples.
    pub fn fit_v_curve(positions: &[i32], hfr_values: &[f64]) -> Option<CurveFitResult> {
        if positions.len() != hfr_values.len() || positions.len() < 4 {
            return None;
        }

        let mut samples: Vec<(f64, f64)> = positions
            .iter()
            .zip(hfr_values.iter())
            .filter_map(|(position, hfr)| hfr.is_finite().then_some((*position as f64, *hfr)))
            .collect();
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        if samples.len() < 4
            || samples
                .windows(2)
                .any(|pair| (pair[0].0 - pair[1].0).abs() <= f64::EPSILON)
        {
            return None;
        }

        let mean_y = samples.iter().map(|(_, y)| *y).sum::<f64>() / samples.len() as f64;
        let ss_tot = samples
            .iter()
            .map(|(_, y)| (y - mean_y).powi(2))
            .sum::<f64>();
        if ss_tot <= f64::EPSILON {
            return None;
        }

        let mut best: Option<(usize, CurveFitResult)> = None;
        // The sample at `split` belongs to both arms. This anchors both lines at
        // the measured valley while still requiring at least two points per arm.
        for split in 1..samples.len() - 1 {
            let Some((left_slope, left_intercept)) = fit_line(&samples[..=split]) else {
                continue;
            };
            let Some((right_slope, right_intercept)) = fit_line(&samples[split..]) else {
                continue;
            };
            if left_slope >= 0.0 || right_slope <= 0.0 {
                continue;
            }
            let denominator = left_slope - right_slope;
            if denominator.abs() <= f64::EPSILON {
                continue;
            }
            let optimum = (right_intercept - left_intercept) / denominator;
            let min_x = samples.first()?.0;
            let max_x = samples.last()?.0;
            if !optimum.is_finite() || optimum <= min_x || optimum >= max_x {
                continue;
            }
            if !has_two_sided_support(&samples, optimum) {
                continue;
            }
            let predicted_hfr = left_slope * optimum + left_intercept;
            if !predicted_hfr.is_finite() || predicted_hfr <= 0.0 {
                continue;
            }

            let ss_res = samples
                .iter()
                .map(|(x, y)| {
                    let predicted = if *x <= optimum {
                        left_slope * *x + left_intercept
                    } else {
                        right_slope * *x + right_intercept
                    };
                    (y - predicted).powi(2)
                })
                .sum::<f64>();
            let r_squared = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0);
            let candidate = CurveFitResult {
                optimal_position: optimum,
                predicted_hfr,
                r_squared,
                coefficients: vec![left_slope, left_intercept, right_slope, right_intercept],
                method: CurveFitMethod::VCurve,
                position_interval: None,
            };
            if best
                .as_ref()
                .map(|(_, current)| candidate.r_squared > current.r_squared)
                .unwrap_or(true)
            {
                best = Some((split, candidate));
            }
        }
        let (split, mut fit) = best?;
        fit.position_interval = v_position_interval(&samples, split, &fit);
        Some(fit)
    }

    /// Fit a hyperbola to position-HFR samples.
    ///
    /// `HFR(x) = sqrt(a² + c²(x − p)²)`: geometric blur grows linearly with
    /// defocus (slope `c`, the asymptotes) and seeing, sampling and optics set a
    /// floor `a` at best focus `p`. This is the curve ASTAP and NINA fit — NINA
    /// writes it `a·cosh(asinh((p − x)/b))`, the same function with `b = a/c`.
    /// Unlike a parabola it does not bend the wings of a wide sweep toward the
    /// minimum, and unlike a V it does not put a corner where the seeing floor
    /// is round. It has three parameters, one fewer than the V.
    ///
    /// An independent least-squares fit, not a port of NINA's grid search.
    /// Squaring the model gives `HFR² = a² + c²(x − p)²`, a parabola in HFR²,
    /// which supplies a closed-form start; Levenberg–Marquardt then minimises
    /// the ordinary squared HFR residuals — the objective the parabola and V
    /// fits use — so the three R² values stay comparable when the agent picks.
    ///
    /// `coefficients` are `[a, c, p]`: minimum HFR (px), asymptotic slope (px
    /// per step) and best focus (steps).
    pub fn fit_hyperbola(positions: &[i32], hfr_values: &[f64]) -> Option<CurveFitResult> {
        if positions.len() != hfr_values.len() {
            return None;
        }
        // HFR is a radius: zero or negative is a failed measurement, not a
        // point on the curve.
        let samples: Vec<(f64, f64)> = positions
            .iter()
            .zip(hfr_values.iter())
            .filter_map(|(x, y)| (y.is_finite() && *y > 0.0).then_some((*x as f64, *y)))
            .collect();
        if samples.len() < 4 {
            return None;
        }

        let n = samples.len() as f64;
        let mean_y = samples.iter().map(|(_, y)| *y).sum::<f64>() / n;
        let ss_tot = samples
            .iter()
            .map(|(_, y)| (y - mean_y).powi(2))
            .sum::<f64>();
        if ss_tot <= f64::EPSILON {
            return None;
        }

        // Normalise positions so all three parameters are of order one; focuser
        // steps run to tens of thousands while the slope is ~0.01 px/step.
        let origin = samples.iter().map(|(x, _)| *x).sum::<f64>() / n;
        let scale = samples
            .iter()
            .map(|(x, _)| (x - origin).abs())
            .fold(0.0, f64::max);
        if scale <= f64::EPSILON {
            return None;
        }
        let normalised: Vec<(f64, f64)> = samples
            .iter()
            .map(|(x, y)| ((x - origin) / scale, *y))
            .collect();

        let start = hyperbola_start(&normalised)?;
        let [p, a, c] = refine_hyperbola(&normalised, start)?;
        let optimal_position = origin + p * scale;
        let slope = c / scale;

        let min_position = samples
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::INFINITY, f64::min);
        let max_position = samples
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::NEG_INFINITY, f64::max);
        if !(optimal_position.is_finite() && a.is_finite() && a > 0.0 && slope.is_finite())
            || optimal_position <= min_position
            || optimal_position >= max_position
            || !has_two_sided_support(&samples, optimal_position)
        {
            return None;
        }

        let ss_res = normalised
            .iter()
            .map(|(x, y)| (y - hyperbola([p, a, c], *x)).powi(2))
            .sum::<f64>();
        let position_variance_factor = delta_variance_factor(
            normalised.iter().map(|(x, _)| {
                let theta = [p, a, c];
                hyperbola_jacobian(theta, *x, hyperbola(theta, *x))
            }),
            [1.0, 0.0, 0.0],
        );
        Some(CurveFitResult {
            optimal_position,
            predicted_hfr: a,
            r_squared: (1.0 - ss_res / ss_tot).clamp(0.0, 1.0),
            coefficients: vec![a, slope, optimal_position],
            method: CurveFitMethod::Hyperbola,
            position_interval: position_variance_factor.and_then(|factor| {
                position_interval(
                    &samples,
                    optimal_position,
                    (min_position, max_position),
                    ss_res,
                    3,
                    factor * scale * scale,
                )
            }),
        })
    }
}

/// `sqrt(a² + c²(x − p)²)` for `theta = [p, a, c]`.
fn hyperbola(theta: [f64; 3], x: f64) -> f64 {
    let [p, a, c] = theta;
    (a * a + c * c * (x - p) * (x - p)).sqrt()
}

/// d/dp, d/da, d/dc of `sqrt(a² + c²(x − p)²)` in the fitted coordinate.
fn hyperbola_jacobian([p, a, c]: [f64; 3], x: f64, predicted: f64) -> [f64; 3] {
    let u = x - p;
    [-c * c * u / predicted, a / predicted, c * u * u / predicted]
}

/// Closed-form start: least-squares parabola through `(x, HFR²)`.
///
/// `HFR² = c²x² − 2c²p·x + (c²p² + a²)`, so the parabola's curvature gives `c`,
/// its vertex `p`, and its vertex height `a²`. Noise can push that height to or
/// below zero on a sharp, V-like curve; the floor then starts at half the
/// smallest measured HFR and the refinement finds the true value.
fn hyperbola_start(samples: &[(f64, f64)]) -> Option<[f64; 3]> {
    let (mut sx, mut sx2, mut sx3, mut sx4) = (0.0, 0.0, 0.0, 0.0);
    let (mut sy, mut sxy, mut sx2y) = (0.0, 0.0, 0.0);
    for (x, hfr) in samples {
        let y = hfr * hfr;
        let x2 = x * x;
        sx += x;
        sx2 += x2;
        sx3 += x2 * x;
        sx4 += x2 * x2;
        sy += y;
        sxy += x * y;
        sx2y += x2 * y;
    }
    let n = samples.len() as f64;
    let [curvature, linear, constant] = solve_3x3(
        [[sx4, sx3, sx2], [sx3, sx2, sx], [sx2, sx, n]],
        [sx2y, sxy, sy],
    )?;
    if !(curvature.is_finite() && curvature > 0.0) {
        return None;
    }
    let p = -linear / (2.0 * curvature);
    let floor_squared = constant - linear * linear / (4.0 * curvature);
    let smallest = samples
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::INFINITY, f64::min);
    let a = if floor_squared > 0.0 {
        floor_squared.sqrt()
    } else {
        0.5 * smallest
    };
    Some([p, a, curvature.sqrt()])
}

/// Levenberg–Marquardt on ordinary HFR residuals, keeping `a, c > 0`.
fn refine_hyperbola(samples: &[(f64, f64)], start: [f64; 3]) -> Option<[f64; 3]> {
    let cost = |theta: [f64; 3]| -> f64 {
        samples
            .iter()
            .map(|(x, y)| (y - hyperbola(theta, *x)).powi(2))
            .sum()
    };
    let mut theta = start;
    let mut current = cost(theta);
    if !current.is_finite() {
        return None;
    }
    let mut lambda = 1e-3;

    for _ in 0..200 {
        let mut jtj = [[0.0_f64; 3]; 3];
        let mut jtr = [0.0_f64; 3];
        for (x, y) in samples {
            let f = hyperbola(theta, *x);
            if !(f.is_finite() && f > 0.0) {
                return None;
            }
            let gradient = hyperbola_jacobian(theta, *x, f);
            let residual = y - f;
            for i in 0..3 {
                jtr[i] += gradient[i] * residual;
                for k in 0..3 {
                    jtj[i][k] += gradient[i] * gradient[k];
                }
            }
        }

        // Raise the damping until a step lowers the cost without leaving the
        // physical region. If none does, the current point is the minimum.
        let mut stepped = false;
        while lambda < 1e12 {
            let mut damped = jtj;
            for (i, row) in damped.iter_mut().enumerate() {
                row[i] += lambda * jtj[i][i].max(1e-12);
            }
            if let Some(delta) = solve_3x3(damped, jtr) {
                let candidate = [
                    theta[0] + delta[0],
                    theta[1] + delta[1],
                    theta[2] + delta[2],
                ];
                if candidate[1] > 0.0 && candidate[2] > 0.0 {
                    let next = cost(candidate);
                    if next.is_finite() && next <= current {
                        let settled = current - next <= 1e-14 * current.max(f64::MIN_POSITIVE)
                            || delta
                                .iter()
                                .zip(candidate.iter())
                                .all(|(d, t)| d.abs() <= 1e-12 * t.abs().max(1.0));
                        theta = candidate;
                        current = next;
                        lambda = (lambda * 0.3).max(1e-12);
                        if settled {
                            return Some(theta);
                        }
                        stepped = true;
                        break;
                    }
                }
            }
            lambda *= 10.0;
        }
        if !stepped {
            break;
        }
    }
    Some(theta)
}

fn fit_line(samples: &[(f64, f64)]) -> Option<(f64, f64)> {
    if samples.len() < 2 {
        return None;
    }
    let n = samples.len() as f64;
    let mean_x = samples.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = samples.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let denominator = samples
        .iter()
        .map(|(x, _)| (x - mean_x).powi(2))
        .sum::<f64>();
    if denominator <= f64::EPSILON {
        return None;
    }
    let slope = samples
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>()
        / denominator;
    Some((slope, mean_y - slope * mean_x))
}

fn parabola_position_interval(
    samples: &[(f64, f64)],
    origin: f64,
    curvature: f64,
    optimum: f64,
    residual_sum: f64,
    support: (f64, f64),
) -> Option<FocusPositionInterval> {
    let scale = (support.0 - origin).abs().max((support.1 - origin).abs());
    let curvature = curvature * scale * scale;
    let vertex = (optimum - origin) / scale;
    // In normalized coordinates the vertex is -b/(2a).
    let derivative = [-vertex / curvature, -0.5 / curvature, 0.0];
    let factor = delta_variance_factor(
        samples.iter().map(|(x, _)| {
            let x = (x - origin) / scale;
            [x * x, x, 1.0]
        }),
        derivative,
    )?;
    position_interval(
        samples,
        optimum,
        support,
        residual_sum,
        3,
        factor * scale * scale,
    )
}

/// The position delta variance in the fitted coordinate, per unit residual
/// variance. Equilibrating the columns keeps a tiny unit or a large motor
/// offset from deciding whether the local fit is genuinely singular.
fn delta_variance_factor(
    jacobian: impl Iterator<Item = [f64; 3]>,
    derivative: [f64; 3],
) -> Option<f64> {
    let mut normal = [[0.0; 3]; 3];
    for row in jacobian {
        for (i, value) in row.iter().enumerate() {
            for (j, other) in row.iter().enumerate() {
                normal[i][j] += value * other;
            }
        }
    }
    let norms = std::array::from_fn::<_, 3, _>(|i| normal[i][i].sqrt());
    if norms.iter().any(|norm| !norm.is_finite() || *norm <= 0.0) {
        return None;
    }
    for (i, row) in normal.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value /= norms[i] * norms[j];
        }
    }
    let (a, b, c) = (normal[0][1], normal[0][2], normal[1][2]);
    let determinant = 1.0 + 2.0 * a * b * c - a * a - b * b - c * c;
    if !determinant.is_finite() || determinant <= f64::EPSILON.sqrt() {
        return None;
    }
    let derivative = std::array::from_fn(|i| derivative[i] / norms[i]);
    let solved = solve_3x3(normal, derivative)?;
    Some(derivative.into_iter().zip(solved).map(|(a, b)| a * b).sum())
}

/// Weights of the fitted line's prediction at the normalized origin.
struct ArmDesign {
    count: f64,
    mean_x: f64,
    spread: f64,
}

impl ArmDesign {
    fn new(samples: &[(f64, f64)]) -> Option<Self> {
        let count = samples.len() as f64;
        let mean_x = samples.iter().map(|(x, _)| *x).sum::<f64>() / count;
        let spread = samples.iter().map(|(x, _)| (x - mean_x).powi(2)).sum();
        (spread > f64::EPSILON).then_some(Self {
            count,
            mean_x,
            spread,
        })
    }

    fn prediction_weight(&self, x: f64) -> f64 {
        1.0 / self.count - self.mean_x * (x - self.mean_x) / self.spread
    }
}

fn v_position_interval(
    samples: &[(f64, f64)],
    split: usize,
    fit: &CurveFitResult,
) -> Option<FocusPositionInterval> {
    let &[left_slope, _, right_slope, _] = fit.coefficients.as_slice() else {
        return None;
    };
    let optimum = fit.optimal_position;
    // The split sample is shared by the original fits. The adjacent exclusive
    // measurements bound the region that supports this particular split.
    let support = (samples[split - 1].0, samples[split + 1].0);
    if optimum <= support.0 || optimum >= support.1 {
        return None;
    }
    let scale = (samples.first()?.0 - optimum)
        .abs()
        .max((samples.last()?.0 - optimum).abs());
    let normalized: Vec<_> = samples
        .iter()
        .map(|(x, y)| ((x - optimum) / scale, *y))
        .collect();
    let left = ArmDesign::new(&normalized[..=split])?;
    let right = ArmDesign::new(&normalized[split..])?;
    let left_slope = left_slope * scale;
    let right_slope = right_slope * scale;
    let mut residual_sum = 0.0;
    let mut squared_weights = 0.0;
    for (index, &(x, y)) in normalized.iter().enumerate() {
        let mut difference_weight = 0.0;
        // Pool within-arm residuals, counting the shared observation once by
        // averaging its two squared residuals. Use n-4 df for the two lines.
        let weight = if index == split { 0.5 } else { 1.0 };
        if index <= split {
            difference_weight -= left.prediction_weight(x);
            residual_sum += weight * (y - (fit.predicted_hfr + left_slope * x)).powi(2);
        }
        if index >= split {
            difference_weight += right.prediction_weight(x);
            residual_sum += weight * (y - (fit.predicted_hfr + right_slope * x)).powi(2);
        }
        // Combine the shared observation's two sensitivities before squaring.
        squared_weights += difference_weight.powi(2);
    }
    let factor = squared_weights * (scale / (left_slope - right_slope)).powi(2);
    position_interval(samples, optimum, support, residual_sum, 4, factor)
}

/// Approximate Student-t delta interval for independent, equal-variance
/// observations, conditional on the selected model and (for a V) its split.
fn position_interval(
    samples: &[(f64, f64)],
    optimum: f64,
    support: (f64, f64),
    residual_sum: f64,
    parameters: usize,
    variance_factor: f64,
) -> Option<FocusPositionInterval> {
    let df = samples.len().checked_sub(parameters)?;
    let critical = t_975(df)?;
    // The run fitter supplies one median per position. Do not interpret a
    // repeated position from another caller as an independent median.
    let distinct: std::collections::BTreeSet<_> = samples.iter().map(|(x, _)| *x as i32).collect();
    if distinct.len() != samples.len() {
        return None;
    }
    let (min_y, max_y) = samples
        .iter()
        .map(|(_, y)| *y)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), y| {
            (lo.min(y), hi.max(y))
        });
    let resolution = min_y.abs().max(max_y.abs()) * f64::EPSILON.sqrt();
    let residual_variance = residual_sum / df as f64;
    if max_y - min_y <= resolution || residual_variance <= resolution.powi(2) {
        return None;
    }
    let half_width = critical * (residual_variance * variance_factor).sqrt();
    let (lower, upper) = (optimum - half_width, optimum + half_width);
    (support.0 < lower && lower < optimum && optimum < upper && upper < support.1).then_some(
        FocusPositionInterval {
            level: 0.95,
            lower,
            upper,
        },
    )
}

fn t_975(df: usize) -> Option<f64> {
    // 0.975 column of the NIST/SEMATECH Engineering Statistics Handbook:
    // https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    if df <= T.len() {
        return T.get(df.checked_sub(1)?).copied();
    }
    // Cornish–Fisher expansion around the normal 0.975 quantile.
    let z: f64 = 1.959_963_984_54;
    let n = df as f64;
    Some(
        z + (z.powi(3) + z) / (4.0 * n)
            + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * n.powi(2)),
    )
}

/// A focus minimum is actionable only when the sweep genuinely brackets it.
/// Two distinct measurements on each side keep a noisy endpoint/shoulder from
/// looking like a high-R2 minimum with no observed rising arm.
fn has_two_sided_support(samples: &[(f64, f64)], optimum: f64) -> bool {
    samples.iter().filter(|(x, _)| *x < optimum).count() >= 2
        && samples.iter().filter(|(x, _)| *x > optimum).count() >= 2
}

fn percentile(values: &[f32], q: f64) -> f32 {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let idx = ((finite.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    finite[idx]
}

/// Robust sky sigma via the median absolute deviation (MAD x 1.4826). Used only
/// to set the centroid detection threshold, so star pixels barely bias it.
fn robust_sigma(values: &[f32], median: f64) -> f64 {
    let mut deviations: Vec<f64> = values
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| (*v as f64 - median).abs())
        .collect();
    if deviations.is_empty() {
        return 0.0;
    }
    deviations.sort_by(|a, b| a.total_cmp(b));
    deviations[deviations.len() / 2] * 1.4826
}

/// One curve-of-growth pass within `max_radius`. `radial` is `(radius, residual)`
/// sorted ascending by radius. Returns `(half_flux_radius, total_flux)` using an
/// UNCLIPPED cumulative sum so zero-mean sky noise cancels instead of forming a
/// positive pedestal. The half-flux crossing lies in the steeply-rising stellar
/// core, so it is robust to noise wiggles in the wings.
fn cog_half_radius(radial: &[(f64, f64)], max_radius: f64) -> Option<(f64, f64)> {
    let mut radii: Vec<f64> = Vec::new();
    let mut cumulative: Vec<f64> = Vec::new();
    let mut running = 0.0_f64;
    for &(r, v) in radial {
        if r > max_radius {
            break; // radial is sorted ascending, so nothing further qualifies
        }
        running += v;
        radii.push(r);
        cumulative.push(running);
    }
    if radii.len() < 4 {
        return None;
    }
    let total = *cumulative.last().unwrap();
    if total <= 0.0 {
        return None;
    }

    let half = 0.5 * total;
    let idx = cumulative.iter().position(|&c| c >= half)?;
    if idx == 0 {
        return Some((radii[0], total));
    }
    let (c0, c1) = (cumulative[idx - 1], cumulative[idx]);
    let (r0, r1) = (radii[idx - 1], radii[idx]);
    let hfr = if (c1 - c0).abs() < f64::EPSILON {
        r1
    } else {
        r0 + (half - c0) / (c1 - c0) * (r1 - r0)
    };
    Some((hfr, total))
}

fn solve_3x3(mut matrix: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let pivot =
            (col..3).max_by(|a, b| matrix[*a][col].abs().total_cmp(&matrix[*b][col].abs()))?;
        if matrix[pivot][col].abs() <= f64::EPSILON {
            return None;
        }
        matrix.swap(col, pivot);
        rhs.swap(col, pivot);

        let divisor = matrix[col][col];
        for c in col..3 {
            matrix[col][c] /= divisor;
        }
        rhs[col] /= divisor;

        for row in 0..3 {
            if row == col {
                continue;
            }
            let factor = matrix[row][col];
            for c in col..3 {
                matrix[row][c] -= factor * matrix[col][c];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    Some(rhs)
}

#[cfg(test)]
mod tests {
    use super::{ClassicalFocusSolver, CropSky, CurveFitMethod, CurveFitResult};

    #[test]
    fn hfr_is_finite_for_centered_star_crop() {
        let width = 9;
        let height = 9;
        let mut image = vec![10.0_f32; width * height];
        let center = (height / 2) * width + (width / 2);
        image[center] = 110.0;
        image[center - 1] = 60.0;
        image[center + 1] = 60.0;
        image[center - width] = 60.0;
        image[center + width] = 60.0;

        let hfr = ClassicalFocusSolver::compute_hfr(&image, width, height);

        assert!(hfr.is_finite());
        assert!((0.0..=1.0).contains(&hfr));
    }

    // Deterministic pseudo-noise (no rand dependency in tests).
    fn lcg_noise(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Map high bits to roughly [-1, 1).
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }

    fn gaussian_star(
        size: usize,
        hfr: f32,
        sky: f32,
        amp: f32,
        read_noise: f32,
        seed: u64,
    ) -> Vec<f32> {
        let sigma = hfr / (2.0 * std::f32::consts::LN_2).sqrt();
        let c = size as f32 / 2.0 - 0.5;
        let mut state = seed.max(1);
        let mut pixels = vec![0.0_f32; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - c;
                let dy = y as f32 - c;
                let star = amp * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                pixels[y * size + x] = sky + star + read_noise * lcg_noise(&mut state);
            }
        }
        pixels
    }

    #[test]
    fn legacy_entry_point_is_the_explicit_legacy_crop_sky() {
        // The legacy wrapper must stay bit-identical to passing its own crop
        // sky explicitly, so the sky-input API change cannot move legacy HFR.
        for (size, seed) in [(31usize, 3), (64, 4), (96, 5)] {
            let img = gaussian_star(size, 2.5, 100.0, 3000.0, 25.0, seed);
            let (level, sigma) = ClassicalFocusSolver::legacy_crop_sky(&img);
            let explicit = ClassicalFocusSolver::compute_hfr_with_sky(
                &img,
                size,
                size,
                &CropSky::Uniform { level, sigma },
            );
            let legacy = ClassicalFocusSolver::compute_hfr(&img, size, size);
            assert_eq!(legacy.to_bits(), explicit.to_bits());
        }
    }

    #[test]
    fn legacy_crop_sky_absorbs_a_constant_offset() {
        // Characterization (BGE-13): the legacy path re-derives its sky from
        // the crop, so a constant pedestal leaves HFR unchanged.
        let img = gaussian_star(64, 3.0, 100.0, 3000.0, 25.0, 9);
        let shifted: Vec<f32> = img.iter().map(|v| v + 500.0).collect();
        let a = ClassicalFocusSolver::compute_hfr(&img, 64, 64);
        let b = ClassicalFocusSolver::compute_hfr(&shifted, 64, 64);
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }

    #[test]
    fn per_pixel_sky_removes_a_gradient_the_crop_median_cannot() {
        // A 3 px HFR star on a steep linear sky gradient. The crop median is
        // one number, so half the crop is over- and half under-subtracted and
        // the residual ramp enters the curve of growth. The true per-pixel sky
        // recovers the width.
        let size = 64usize;
        let truth = 3.0_f32;
        let star = gaussian_star(size, truth, 0.0, 3000.0, 20.0, 11);
        let level: Vec<f32> = (0..size * size)
            .map(|i| 1000.0 + 40.0 * (i % size) as f32)
            .collect();
        let img: Vec<f32> = star.iter().zip(&level).map(|(s, b)| s + b).collect();
        let sigma = vec![20.0_f32 / 3.0_f32.sqrt(); size * size];

        let local = ClassicalFocusSolver::compute_hfr_with_sky(
            &img,
            size,
            size,
            &CropSky::PerPixel {
                level: &level,
                sigma: &sigma,
            },
        ) as f32;
        let legacy = ClassicalFocusSolver::compute_hfr(&img, size, size) as f32;
        assert!((local - truth).abs() < 0.3, "per-pixel sky HFR {local}");
        // On this ramp the crop median leaves no positive curve of growth at
        // all (NaN); in milder gradients it is merely biased.
        assert!(
            legacy.is_nan() || (legacy - truth).abs() > (local - truth).abs(),
            "legacy {legacy} vs per-pixel {local}"
        );
    }

    #[test]
    fn per_pixel_sky_refuses_unresolved_noise_and_mismatched_maps() {
        let img = gaussian_star(32, 2.0, 100.0, 3000.0, 10.0, 2);
        let level = vec![100.0_f32; 32 * 32];
        let mut sigma = vec![5.0_f32; 32 * 32];
        sigma[7] = 0.0;
        let sky = CropSky::PerPixel {
            level: &level,
            sigma: &sigma,
        };
        assert!(ClassicalFocusSolver::compute_hfr_with_sky(&img, 32, 32, &sky).is_nan());
        let short = vec![5.0_f32; 10];
        let sky = CropSky::PerPixel {
            level: &level,
            sigma: &short,
        };
        assert!(ClassicalFocusSolver::compute_hfr_with_sky(&img, 32, 32, &sky).is_nan());
    }

    #[test]
    fn hfr_is_stable_across_noise_and_crop_size() {
        // A true 3 px HFR star must measure ~3 px regardless of noise level and
        // crop size — the property the old clipped, whole-crop integrator broke
        // (it drifted to 16 px at high noise and 21 px on a 128 px crop).
        let truth = 3.0_f32;
        for (amp, noise, seed) in [(6000.0, 0.0, 1), (3000.0, 25.0, 2), (1500.0, 60.0, 3)] {
            let img = gaussian_star(64, truth, 100.0, amp, noise, seed);
            let hfr = ClassicalFocusSolver::compute_hfr(&img, 64, 64) as f32;
            assert!(
                (hfr - truth).abs() < 0.6,
                "noise={noise}: HFR {hfr} strayed from {truth}"
            );
        }
        for size in [32usize, 64, 96, 128] {
            let img = gaussian_star(size, truth, 100.0, 3000.0, 25.0, 7);
            let hfr = ClassicalFocusSolver::compute_hfr(&img, size, size) as f32;
            assert!(
                (hfr - truth).abs() < 0.6,
                "crop={size}: HFR {hfr} strayed from {truth}"
            );
        }
    }

    #[test]
    fn parabola_fit_finds_known_minimum() {
        let positions = [900, 950, 1000, 1050, 1100];
        let hfr_values: Vec<f64> = positions
            .iter()
            .map(|position| 1.0 + ((*position - 1000) as f64 / 100.0).powi(2))
            .collect();

        let fit = ClassicalFocusSolver::fit_parabola(&positions, &hfr_values).unwrap();

        assert!(matches!(fit.method, CurveFitMethod::Parabola));
        assert!((fit.optimal_position - 1000.0).abs() < 0.001);
        assert!((fit.predicted_hfr - 1.0).abs() < 0.001);
        assert!(fit.r_squared > 0.999);
        assert!(fit.position_interval.is_none());
    }

    #[test]
    fn parabola_interval_matches_independent_linear_covariance() {
        let positions = [9700, 9800, 9900, 10_000, 10_100, 10_200, 10_300];
        let hfr = [4.03, 3.06, 2.44, 2.17, 2.47, 3.10, 4.08];
        let fit = ClassicalFocusSolver::fit_parabola(&positions, &hfr).unwrap();
        let interval = fit.position_interval.unwrap();

        // NumPy least squares on [x², x, 1], covariance s²(XᵀX)⁻¹, t(4)=2.776.
        assert_eq!(interval.level, 0.95);
        assert!(
            (interval.lower - 9992.341389614).abs() < 1e-7,
            "{interval:?}"
        );
        assert!(
            (interval.upper - 10_003.107851926).abs() < 1e-7,
            "{interval:?}"
        );

        let mut payload = serde_json::to_value(&fit).unwrap();
        let decoded: CurveFitResult = serde_json::from_value(payload.clone()).unwrap();
        assert_eq!(decoded.position_interval, Some(interval));
        payload.as_object_mut().unwrap().remove("position_interval");
        let legacy: CurveFitResult = serde_json::from_value(payload).unwrap();
        assert!(legacy.position_interval.is_none());
        assert!(serde_json::to_value(legacy)
            .unwrap()
            .get("position_interval")
            .is_none());
    }

    #[test]
    fn parabola_omits_intervals_for_unbracketed_flat_and_repeated_measurements() {
        let positions = [9800, 9900, 10_000, 10_100, 10_200];
        // These quadratic minima are inside the sweep. The first interval
        // exceeds its span and the second fit is effectively flat.
        for hfr in [
            [5.0, 5.0, 1.0, 5.0, 5.0],
            [4.000000002, 4.000000001, 4.0, 4.000000001, 4.000000002],
        ] {
            let fit = ClassicalFocusSolver::fit_parabola(&positions, &hfr).unwrap();
            assert!(fit.position_interval.is_none());
        }

        let repeated = [9800, 9900, 10_000, 10_000, 10_100, 10_200];
        let hfr = [4.0, 2.5, 1.9, 2.1, 2.54, 4.04];
        let fit = ClassicalFocusSolver::fit_parabola(&repeated, &hfr).unwrap();
        assert!(fit.position_interval.is_none());
    }

    #[test]
    fn parabola_rejects_minimum_without_two_sided_support() {
        // This is an exact upward parabola, but its vertex lies between the first
        // two samples. The fit alone is excellent; the sweep did not bracket the
        // minimum well enough to command a move.
        let positions = [900, 950, 1000, 1050, 1100];
        let hfr_values: Vec<f64> = positions
            .iter()
            .map(|position| 1.0 + ((*position - 925) as f64 / 100.0).powi(2))
            .collect();

        assert!(ClassicalFocusSolver::fit_parabola(&positions, &hfr_values).is_none());
    }

    #[test]
    fn v_curve_fits_two_arms_and_intersection() {
        let fit = ClassicalFocusSolver::fit_v_curve(
            &[800, 900, 1000, 1100, 1200],
            &[5.0, 3.0, 1.0, 3.0, 5.0],
        )
        .unwrap();

        assert!(matches!(fit.method, CurveFitMethod::VCurve));
        assert!((fit.optimal_position - 1000.0).abs() < 1e-6);
        assert!((fit.predicted_hfr - 1.0).abs() < 1e-6);
        assert!(fit.r_squared > 0.999);
        assert!(fit.position_interval.is_none());
    }

    #[test]
    fn v_interval_matches_independent_covariance_with_shared_anchor() {
        let positions = [9700, 9800, 9900, 10_000, 10_100, 10_200, 10_300];
        let hfr = [5.06, 3.73, 2.39, 1.14, 2.71, 4.32, 5.45];
        let fit = ClassicalFocusSolver::fit_v_curve(&positions, &hfr).unwrap();
        let interval = fit.position_interval.unwrap();

        // The selected NumPy least-squares arms both include position 10000.
        // Their difference uses one weight for that observation, t(3)=3.182.
        assert!((fit.optimal_position - 9996.056439942).abs() < 1e-7);
        assert!(
            (interval.lower - 9985.478129948).abs() < 1e-7,
            "{interval:?}"
        );
        assert!(
            (interval.upper - 10_006.634749937).abs() < 1e-7,
            "{interval:?}"
        );
    }

    #[test]
    fn v_interval_omits_sweep_without_residual_degrees_of_freedom() {
        let fit =
            ClassicalFocusSolver::fit_v_curve(&[900, 1000, 1100, 1200], &[3.0, 1.1, 1.3, 3.4])
                .unwrap();
        assert!(fit.position_interval.is_none());
    }

    #[test]
    fn v_curve_rejects_unbracketed_monotonic_sweep() {
        assert!(ClassicalFocusSolver::fit_v_curve(
            &[800, 900, 1000, 1100, 1200],
            &[5.0, 4.0, 3.0, 2.0, 1.0],
        )
        .is_none());
    }

    fn hyperbola_curve(positions: &[i32], best: f64, floor: f64, slope: f64) -> Vec<f64> {
        positions
            .iter()
            .map(|x| (floor * floor + (slope * (*x as f64 - best)).powi(2)).sqrt())
            .collect()
    }

    #[test]
    fn hyperbola_recovers_a_known_curve() {
        let positions: Vec<i32> = (0..10).map(|i| 9_800 + 100 * i).collect();
        let hfr = hyperbola_curve(&positions, 10_237.0, 1.8, 0.02);

        let fit = ClassicalFocusSolver::fit_hyperbola(&positions, &hfr).unwrap();

        assert!(matches!(fit.method, CurveFitMethod::Hyperbola));
        assert!(
            (fit.optimal_position - 10_237.0).abs() < 1e-3,
            "{}",
            fit.optimal_position
        );
        assert!((fit.predicted_hfr - 1.8).abs() < 1e-6);
        assert!((fit.coefficients[1] - 0.02).abs() < 1e-9);
        assert!(fit.r_squared > 0.999_999);
        assert!(fit.position_interval.is_none());
    }

    #[test]
    fn hyperbola_is_not_pulled_by_a_lopsided_wide_sweep() {
        // A sweep starting just inside focus and running far out on one side.
        // Far from focus the curve is a straight line, which a parabola can
        // only follow by sliding its vertex toward the long arm.
        let positions: Vec<i32> = (0..13).map(|i| 9_700 + 100 * i).collect();
        let hfr = hyperbola_curve(&positions, 10_000.0, 2.0, 0.015);

        let hyperbola = ClassicalFocusSolver::fit_hyperbola(&positions, &hfr).unwrap();
        let parabola = ClassicalFocusSolver::fit_parabola(&positions, &hfr).unwrap();

        assert!((hyperbola.optimal_position - 10_000.0).abs() < 0.5);
        let parabola_error = (parabola.optimal_position - 10_000.0).abs();
        assert!(parabola_error > 20.0, "parabola error {parabola_error}");
        assert!(hyperbola.r_squared > parabola.r_squared);
    }

    #[test]
    fn hyperbola_tolerates_measurement_noise() {
        let positions: Vec<i32> = (0..11).map(|i| 9_500 + 100 * i).collect();
        let mut seed = 11;
        let hfr: Vec<f64> = hyperbola_curve(&positions, 10_020.0, 2.2, 0.012)
            .iter()
            .map(|y| y * (1.0 + 0.03 * lcg_noise(&mut seed) as f64))
            .collect();

        let fit = ClassicalFocusSolver::fit_hyperbola(&positions, &hfr).unwrap();

        assert!(
            (fit.optimal_position - 10_020.0).abs() < 25.0,
            "{}",
            fit.optimal_position
        );
        assert!(fit.r_squared > 0.98, "{}", fit.r_squared);
        let interval = fit.position_interval.unwrap();
        assert!(
            interval.lower < 10_020.0 && 10_020.0 < interval.upper,
            "{interval:?}"
        );
    }

    #[test]
    fn hyperbola_agrees_with_nina_on_its_reference_curve() {
        // NINA's HyperbolicFittingTest feeds HFR = 2 + (x - 5)² at x = 1..9 and
        // expects best focus at 5. Symmetric samples must put it exactly there.
        let positions: Vec<i32> = (1..=9).collect();
        let hfr: Vec<f64> = positions
            .iter()
            .map(|x| 2.0 + ((*x - 5) as f64).powi(2))
            .collect();

        let fit = ClassicalFocusSolver::fit_hyperbola(&positions, &hfr).unwrap();

        assert!(
            (fit.optimal_position - 5.0).abs() < 1e-9,
            "{}",
            fit.optimal_position
        );
        assert!(fit.predicted_hfr > 0.0 && fit.predicted_hfr < 2.0);
    }

    #[test]
    fn hyperbola_refuses_what_the_sweep_did_not_measure() {
        let positions = [800, 900, 1000, 1100, 1200];
        // Monotonic: no minimum inside the sweep.
        assert!(
            ClassicalFocusSolver::fit_hyperbola(&positions, &[5.0, 4.0, 3.0, 2.0, 1.5]).is_none()
        );
        // NINA's degenerate inputs: a zero HFR is a failed measurement, which
        // leaves too few points to fit.
        assert!(
            ClassicalFocusSolver::fit_hyperbola(&[1000, 1100, 1200], &[18.0, 0.0, 0.0]).is_none()
        );
        assert!(ClassicalFocusSolver::fit_hyperbola(
            &[900, 1000, 1000, 1100, 1200],
            &[18.0, 18.0, 18.0, 0.0, 0.0]
        )
        .is_none());
        // Flat: no curve to fit.
        assert!(ClassicalFocusSolver::fit_hyperbola(&positions, &[3.0; 5]).is_none());
        assert!(ClassicalFocusSolver::fit_hyperbola(&positions, &[3.0; 4]).is_none());
        // An exact curve whose minimum has one sample beside it: an excellent
        // fit, but not a bracketed one.
        let hfr = hyperbola_curve(&positions, 840.0, 1.5, 0.02);
        assert!(ClassicalFocusSolver::fit_hyperbola(&positions, &hfr).is_none());
    }
}
