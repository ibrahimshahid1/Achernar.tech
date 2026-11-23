/*
 * SharedObservation fixtures, one per QualityStatus, in the daemon's serde
 * output (achernar-daemon vision/shared_observation.rs, quality.rs,
 * background_model.rs; every field in struct order, `fqe_prototype` omitted
 * when false as `skip_serializing_if` does). Test and Lab data only.
 *
 * `withPlaceholderZeros` is the plan's S5(d) derived variant: the zeros an
 * older daemon (and today's `star_count`, `star_count_used` and tallies)
 * publish for an unmeasured frame. It changes `background_adu`,
 * `sky_background_adu`, `background_sigma`, `snr_proxy_median`,
 * `saturation_fraction`, `cloud_probability`, `trailing_severity`,
 * `star_count`, `star_count_used` and every tally to 0.
 */

import type { ObservationStatus } from "./visionObservation";

type Json = Record<string, unknown>;

export const FIXTURE_TIMESTAMP = "2026-11-23T21:04:05.250Z";

const ZERO_TALLIES = {
  saturated: 0,
  edge_truncated: 0,
  low_snr: 0,
  too_few_pixels: 0,
  elongated: 0,
  blended: 0,
  invalid_hfr: 0,
  masked_support: 0,
  deblended: 0,
  invalid_noise_support: 0,
};

const measuredBackground: Json = {
  schema_version: 1,
  method: "sep_spatial_mesh",
  method_version: 1,
  library: "sep",
  library_version: "1.4.1",
  requested_method: "sep_spatial_mesh",
  config: {},
  config_sha256: "5b1f0c",
  level_status: "measured",
  noise_status: "measured",
  reasons: [],
  backend_error: null,
  units: "adu",
  coordinate_frame: "analysis_pixel",
  width: 1024,
  height: 768,
  noise_source: "sep_rms_map",
  support: { total_pixels: 786432, usable_pixels: 781200, clipped_sample_pixels: 702000, masks: {}, saturation_evidence: "native_clip_mask" },
  level: 812.4,
  level_definition: "median of the background map over usable pixels",
  rms: 9.5,
  rms_definition: "median of the RMS map over usable pixels",
  mesh: null,
  plane: { gx_per_px: 0.012, gy_per_px: -0.004, residual_rms: 1.8 },
  plane_unavailable_reason: null,
  bright_pixel_significance: 6.2,
  saturation_fraction: 0.0004,
};

const unavailableBackground: Json = {
  ...measuredBackground,
  level_status: "unavailable",
  noise_status: "unavailable",
  reasons: ["frame_smaller_than_mesh_grid"],
  level: null,
  rms: null,
  plane: null,
  plane_unavailable_reason: "no_spatial_model",
  bright_pixel_significance: null,
  saturation_fraction: null,
};

const detection: Json = {
  method: "sep_extract",
  config_sha256: "77034b3d",
  crop_sky_source: "parent_background_map",
  noise_floor_applied: false,
  objects_detected: 14,
  objects_deblended: 1,
  objects_truncated: 0,
};

/** `SharedObservation::empty()`: no measurement, zero counts, status NoUsableStars. */
function empty(): Json {
  return {
    timestamp: FIXTURE_TIMESTAMP,
    analysis_descriptor: null,
    analysis_unavailable_reason: null,
    fqe_unavailable_reason: null,
    status: "NoUsableStars",
    rejection_reasons: [],
    hfr_px: null,
    hfd_px: null,
    fwhm_px: null,
    image_fwhm_arcsec: null,
    quality_uncertainty: null,
    hfr_log_sigma: null,
    star_count: 0,
    star_count_used: 0,
    star_rejections: { ...ZERO_TALLIES },
    gate_diagnostics: null,
    star_gates_config_sha256: null,
    fqe_hfr_px: null,
    fqe_sigma_log_hfr: null,
    fqe_star_count: null,
    fqe_model_version: null,
    fqe_calibrated: null,
    cloud_probability: null,
    cloud_event: "None",
    cloud_unavailable_reason: null,
    trailing_severity: null,
    trailing_axis: null,
    trailing_direction_pa: null,
    ted: null,
    trailing_unavailable_reason: null,
    trailing_policy: null,
    background: null,
    detection: null,
    background_adu: null,
    sky_background_adu: null,
    background_sigma: null,
    snr_proxy_median: null,
    saturation_fraction: null,
    saturation_gate: "NotPerformed",
    pointing_error_arcmin: null,
    wcs_residual_arcsec: null,
    last_solve_confidence: null,
    last_solve_at: null,
    last_solve_event_id: null,
    equipment: null,
    coc_context: null,
    observation_valid: false,
  };
}

/** What `set_background` mirrors to the top level (measured values only). */
function backgroundMirrors(background: Json): Json {
  const measured = background.level_status === "measured";
  const noise = background.noise_status === "measured";
  return {
    background,
    background_adu: measured ? background.level : null,
    sky_background_adu: measured ? background.level : null,
    background_sigma: noise ? background.rms : null,
    snr_proxy_median: background.bright_pixel_significance,
    saturation_fraction: background.saturation_fraction,
  };
}

const gated = { saturation_gate: { Applied: { threshold_adu: 16000 } }, star_gates_config_sha256: "77034b3d" };

const BY_STATUS: Record<ObservationStatus, () => Json> = {
  Valid: () => ({
    ...empty(),
    ...backgroundMirrors(measuredBackground),
    ...gated,
    detection,
    status: "Valid",
    hfr_px: 2.1,
    hfd_px: 4.2,
    hfr_log_sigma: 0.12,
    star_count: 14,
    star_count_used: 9,
    star_rejections: { ...ZERO_TALLIES, saturated: 1, low_snr: 3, blended: 1 },
    gate_diagnostics: { annulus_exempt: 0, regrouped_accepted: 1 },
    cloud_probability: 0.08,
    trailing_severity: 0.05,
    trailing_axis: "sensor_x",
    trailing_direction_pa: 12.5,
    trailing_policy: "gated_sources",
    observation_valid: true,
  }),
  NoUsableStars: () => ({
    ...empty(),
    ...backgroundMirrors(measuredBackground),
    ...gated,
    detection,
    rejection_reasons: ["NoValidHfr"],
    star_count: 6,
    star_count_used: 0,
    star_rejections: { ...ZERO_TALLIES, saturated: 2, low_snr: 4 },
    cloud_probability: 0.2,
    trailing_severity: 0.03,
    trailing_axis: "sensor_y",
    trailing_direction_pa: 91,
    trailing_policy: "gated_sources",
  }),
  NoSources: () => ({
    ...empty(),
    ...backgroundMirrors(measuredBackground),
    ...gated,
    detection: { ...detection, objects_detected: 0, objects_deblended: 0 },
    status: "NoSources",
    rejection_reasons: ["NoStellarSources"],
    cloud_probability: 0.91,
    cloud_event: "CloudDetected",
    trailing_unavailable_reason: "no_sources",
  }),
  DetectionUnavailable: () => ({
    ...empty(),
    ...backgroundMirrors(measuredBackground),
    ...gated,
    status: "DetectionUnavailable",
    rejection_reasons: ["DetectionFailed"],
    trailing_unavailable_reason: "detection_unavailable",
  }),
  BackgroundUnavailable: () => ({
    ...empty(),
    ...backgroundMirrors(unavailableBackground),
    status: "BackgroundUnavailable",
    rejection_reasons: ["BackgroundUnavailable"],
    trailing_unavailable_reason: "background_unavailable",
  }),
  EmptyFrame: () => ({
    ...empty(),
    status: "EmptyFrame",
    rejection_reasons: ["NoFinitePixels"],
  }),
  // `SharedObservation::analysis_unavailable(reason)`, as the R50's JPEG live view produces.
  AnalysisUnavailable: () => ({
    ...empty(),
    status: "AnalysisUnavailable",
    rejection_reasons: ["UnqualifiedPixelDomain"],
    analysis_unavailable_reason: "Communication error: Legacy SourceImage pixels have an unqualified decode domain (A04)",
    fqe_unavailable_reason: "FQE disabled: scientific analysis is unavailable",
  }),
};

export const OBSERVATION_STATUSES = Object.keys(BY_STATUS) as ObservationStatus[];

/** A daemon-shaped observation for `status`, with optional field overrides. */
export function daemonObservation(status: ObservationStatus, overrides: Json = {}): Json {
  return { ...BY_STATUS[status](), ...overrides };
}

/** The S5(d) variant: every placeholder field set to 0 (see the header). */
export function withPlaceholderZeros(observation: Json): Json {
  return {
    ...observation,
    background_adu: 0,
    sky_background_adu: 0,
    background_sigma: 0,
    snr_proxy_median: 0,
    saturation_fraction: 0,
    cloud_probability: 0,
    trailing_severity: 0,
    star_count: 0,
    star_count_used: 0,
    star_rejections: { ...ZERO_TALLIES },
  };
}
