/**
 * The daemon's `SharedObservation` (VISION_UPDATE payload): a null-safe parser
 * and the app's one vision feed (redesign plan 4.6, 7.3).
 *
 * Absence stays absent: a measurement the daemon did not make is `null` and
 * renders as "—" with its reason, never as 0. A 0 sky or 0 noise would read
 * as a clean, noiseless frame; a 0 HFR as perfect focus.
 *
 * Background provenance follows the daemon's contract
 * (`vision::background_model::BackgroundResult`, schema 1):
 * - `current`: a versioned `background` result is attached;
 * - `legacy_unverified`: only the old top-level numbers exist (observations
 *   from before the contract). A stored 0 there cannot be told apart from an
 *   unmeasured frame, so those numbers are shown as unverified;
 * - `absent`: no background information.
 *
 * Placeholder zeros are not measurements (plan 4.6, section 0 row 22). The
 * daemon still sends `star_count`, `star_count_used` and the rejection tallies
 * as plain 0 when nothing was counted, and older daemons did the same for the
 * background, cloud and saturation numbers. A field is kept only when the
 * observation's status proves the stage that produces it ran
 * (`measurementScope`); a missing tally is `null`, not 0.
 */

import { useEffect, useMemo } from "react";
import { create } from "zustand";
import { daemonSocket, type DaemonSocket } from "./daemonSocket";
import { useNow } from "./statusStore";

const TALLY_KEYS = [
    "saturated",
    "edge_truncated",
    "low_snr",
    "too_few_pixels",
    "elongated",
    "blended",
    "invalid_hfr",
    "masked_support",
    "deblended",
    "invalid_noise_support",
] as const;

/**
 * Per-reason counts of stars rejected by the daemon's source-validity gates.
 * `null` when the payload has no such tally (older daemons) or when it is not
 * evidence: `saturated` is null unless the saturation gate ran.
 */
export interface StarRejectionTallies {
    saturated: number | null;
    edge_truncated: number | null;
    low_snr: number | null;
    too_few_pixels: number | null;
    elongated: number | null;
    blended: number | null;
    invalid_hfr: number | null;
    masked_support: number | null;
    deblended: number | null;
    /** masked_local_v2: the star's crop touched locally invalid RMS pixels. */
    invalid_noise_support: number | null;
}

/** Accepted stars that needed a v2 gate rule (diagnostics, not rejections). */
export interface GateDiagnostics {
    /** Blend-flagged by the saddle test, accepted as one annulus (donut). */
    annulus_exempt: number;
    /** Regrouped SEP deblend families that were accepted. */
    regrouped_accepted: number;
}

export type BackgroundProvenance = "current" | "legacy_unverified" | "absent";

/**
 * Whether the star-saturation gate could run (daemon `SaturationGate`).
 * Without it a 0 saturated tally reads "clean" whether or not anything was
 * checked.
 */
export type SaturationGateState = "applied" | "native_mask_applied" | "not_performed";

/** The daemon's `QualityStatus` values (vision/quality.rs). */
export type ObservationStatus =
    | "Valid"
    | "EmptyFrame"
    | "AnalysisUnavailable"
    | "NoSources"
    | "NoUsableStars"
    | "BackgroundUnavailable"
    | "DetectionUnavailable";

/** The parts of the daemon's `BackgroundResult` the UI needs. */
export interface BackgroundSummary {
    schemaVersion: number | null;
    /** `legacy_global_clip` or `sep_spatial_mesh`. */
    method: string | null;
    /** What the configuration asked for; differs from `method` on fallback. */
    requestedMethod: string | null;
    libraryVersion: string | null;
    configSha256: string | null;
    /** `measured` | `unavailable`. */
    levelStatus: string | null;
    /** `measured` | `unresolved` | `unavailable`. */
    noiseStatus: string | null;
    reasons: string[];
    backendError: string | null;
    /** Input units: `adu`, `adu_proxy`, or `unverified`. */
    units: string | null;
    noiseSource: string | null;
    /** Frame-level summary of B(x,y); `null` unless measured. */
    level: number | null;
    levelDefinition: string | null;
    /** Frame-level summary of the noise scale; `null` unless measured. */
    rms: number | null;
    rmsDefinition: string | null;
    /** Plane-fit slopes in input units per analysis pixel; `null` when the
     *  method has no spatial model or too few supported meshes. */
    gradientXPerPx: number | null;
    gradientYPerPx: number | null;
    planeResidualRms: number | null;
    saturationEvidence: string | null;
}

export interface SharedObservation {
    timestamp: string;
    /** `timestamp` in epoch ms; `null` when missing or unparseable (never fresh). */
    timestampMs: number | null;
    /** An `ObservationStatus`, or another string from a newer daemon; `null`
     *  when missing. Anything not in `measurementScope` keeps no measurement. */
    status: string | null;
    rejectionReasons: string[];
    /** Why the frame was not analysed (`AnalysisUnavailable`), verbatim. */
    analysisUnavailableReason: string | null;
    analysisDescriptor?: Record<string, unknown> | null;
    fqeUnavailableReason: string | null;
    hfrPx: number | null;
    hfdPx: number | null;
    fwhmPx: number | null;
    imageFwhmArcsec: number | null;
    qualityUncertainty: number | null;
    hfrLogSigma: number | null;
    /** `null` when detection did not run (a current payload whose `detection`
     *  is null, or a status without detection); legacy payloads keep their number. */
    starCount: number | null;
    starCountUsed: number | null;
    /** Why detected stars were not used ("14 detected / 5 used" explained). */
    starRejections: StarRejectionTallies | null;
    /** `null` on payloads from before the v2 star gates. */
    gateDiagnostics: GateDiagnostics | null;
    starGatesConfigSha256: string | null;
    /** `null` when the payload does not say (older daemons). */
    saturationGate: SaturationGateState | null;
    saturationThresholdAdu: number | null;
    /** FQE shadow prediction (px) — informational; classical hfrPx is authority. */
    fqeHfrPx: number | null;
    /** FQE frame log-HFR sigma, comparable to hfrLogSigma. */
    fqeSigmaLogHfr: number | null;
    /** Number of centered gated crops pooled into the FQE result. */
    fqeStarCount: number | null;
    /** Model version that produced the shadow prediction (e.g. "1.1.0"). */
    fqeModelVersion: string | null;
    /** Whether per-star and post-pooling frame calibration were both applied. */
    fqeCalibrated: boolean | null;
    /** The fqe* values came from the opt-in FQE prototype (`[vision.fqe]
     *  prototype = true`, owner authorization F-006): public-archive weights,
     *  not qualified for R50/Z114, never the authority. Label them as such.
     *  `false` when the daemon omits the key (every non-prototype payload). */
    fqePrototype: boolean;
    cloudProbability: number | null;
    /** `None` | `CloudDetected` | `ClearedUp`; `null` when not evaluated. */
    cloudEvent: string | null;
    /** Why a measured frame gave no cloud evidence (`partial_detection_area`). */
    cloudUnavailableReason: string | null;
    /** Not a measurement when `trailingUnavailableReason` is set. */
    trailingSeverity: number | null;
    trailingUnavailableReason: string | null;
    trailingPolicy: string | null;
    trailingAxis: string | null;
    trailingDirectionPa: number | null;
    /** Authoritative background result, when the daemon attached one. */
    background: BackgroundSummary | null;
    backgroundProvenance: BackgroundProvenance;
    /** Deprecated top-level mirrors (see `background`). */
    backgroundAdu: number | null;
    skyBackgroundAdu: number | null;
    backgroundSigma: number | null;
    /** Legacy pixel-significance heuristic, not aperture/PSF SNR. */
    brightPixelSignificance: number | null;
    saturationFraction: number | null;
    detectionMethod: string | null;
    /** From the newest plate solve (its own timestamp), not from this frame. */
    pointingErrorArcmin: number | null;
    wcsResidualArcsec: number | null;
    observationValid: boolean;
}

const num = (v: unknown): number | null => (typeof v === "number" && isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const strings = (v: unknown): string[] =>
    Array.isArray(v) ? v.filter((item): item is string => typeof item === "string") : [];
const record = (v: unknown): Record<string, unknown> | null =>
    v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

export function mapBackground(raw: unknown): BackgroundSummary | null {
    const bg = record(raw);
    if (!bg) return null;
    const plane = record(bg.plane);
    const support = record(bg.support);
    const levelStatus = str(bg.level_status);
    const noiseStatus = str(bg.noise_status);
    return {
        schemaVersion: num(bg.schema_version),
        method: str(bg.method),
        requestedMethod: str(bg.requested_method),
        libraryVersion: str(bg.library_version),
        configSha256: str(bg.config_sha256),
        levelStatus,
        noiseStatus,
        reasons: strings(bg.reasons),
        backendError: str(bg.backend_error),
        units: str(bg.units),
        noiseSource: str(bg.noise_source),
        // Values are only trusted with their status, mirroring the daemon's
        // `level()` / `rms()` accessors.
        level: levelStatus === "measured" ? num(bg.level) : null,
        levelDefinition: str(bg.level_definition),
        rms: noiseStatus === "measured" ? num(bg.rms) : null,
        rmsDefinition: str(bg.rms_definition),
        gradientXPerPx: plane ? num(plane.gx_per_px) : null,
        gradientYPerPx: plane ? num(plane.gy_per_px) : null,
        planeResidualRms: plane ? num(plane.residual_rms) : null,
        saturationEvidence: support ? str(support.saturation_evidence) : null,
    };
}

function mapGateDiagnostics(raw: unknown): GateDiagnostics | null {
    const diag = record(raw);
    if (!diag) return null;
    return {
        annulus_exempt: num(diag.annulus_exempt) ?? 0,
        regrouped_accepted: num(diag.regrouped_accepted) ?? 0,
    };
}

/** serde's external tagging: `"NotPerformed"`, `"NativeMaskApplied"`, `{"Applied": {"threshold_adu": n}}`. */
function mapSaturationGate(raw: unknown): { gate: SaturationGateState | null; thresholdAdu: number | null } {
    if (raw === "NotPerformed") return { gate: "not_performed", thresholdAdu: null };
    if (raw === "NativeMaskApplied") return { gate: "native_mask_applied", thresholdAdu: null };
    const applied = record(record(raw)?.Applied);
    if (applied) return { gate: "applied", thresholdAdu: num(applied.threshold_adu) };
    return { gate: null, thresholdAdu: null };
}

function mapTallies(raw: unknown, saturationGateRan: boolean): StarRejectionTallies | null {
    const tallies = record(raw);
    if (!tallies) return null;
    const out = {} as StarRejectionTallies;
    for (const key of TALLY_KEYS) out[key] = num(tallies[key]);
    // "No star was saturated" is evidence only if the gate could look.
    if (!saturationGateRan) out.saturated = null;
    return out;
}

/** Which measured groups an observation status vouches for (plan 4.6). */
export interface MeasurementScope {
    /** Background mirrors, pixel significance, saturation, trailing, cloud heuristic. */
    frameStats: boolean;
    /** Star counts, rejection tallies, gate diagnostics, FQE star count. */
    counts: boolean;
    /** HFR, HFD, FWHM, image FWHM, their dispersion, and the FQE widths. */
    widths: boolean;
}

const KEEP_ALL: MeasurementScope = { frameStats: true, counts: true, widths: true };
const NO_WIDTHS: MeasurementScope = { frameStats: true, counts: true, widths: false };
const NO_DETECTION: MeasurementScope = { frameStats: true, counts: false, widths: false };
const NOTHING: MeasurementScope = { frameStats: false, counts: false, widths: false };

/**
 * The plan 4.6 table, plus the two statuses it does not list:
 *
 * | Status                                          | Frame stats | Counts | Widths |
 * |-------------------------------------------------|-------------|--------|--------|
 * | Valid                                           | kept        | kept   | kept   |
 * | NoUsableStars, NoSources (a real 0 is possible) | kept        | kept   | null   |
 * | DetectionUnavailable, BackgroundUnavailable     | as sent     | null   | null   |
 * | EmptyFrame, AnalysisUnavailable, other, none    | null        | null   | null   |
 *
 * Detection did not run under the third row, so its 0 counts are not counts.
 * Its frame stats are the background stage's own output, which the daemon
 * nulls when unmeasured (shared_observation.rs `set_background`).
 */
export function measurementScope(status: string | null): MeasurementScope {
    switch (status) {
        case "Valid":
            return KEEP_ALL;
        case "NoUsableStars":
        case "NoSources":
            return NO_WIDTHS;
        case "DetectionUnavailable":
        case "BackgroundUnavailable":
            return NO_DETECTION;
        default:
            return NOTHING;
    }
}

function applyScope(obs: SharedObservation): SharedObservation {
    const scope = measurementScope(obs.status);
    const out = { ...obs };
    if (!scope.widths) {
        out.hfrPx = null;
        out.hfdPx = null;
        out.fwhmPx = null;
        out.imageFwhmArcsec = null;
        out.qualityUncertainty = null;
        out.hfrLogSigma = null;
        out.fqeHfrPx = null;
        out.fqeSigmaLogHfr = null;
    }
    if (!scope.counts) {
        out.starCount = null;
        out.starCountUsed = null;
        out.starRejections = null;
        out.gateDiagnostics = null;
        out.fqeStarCount = null;
    }
    if (!scope.frameStats) {
        out.backgroundAdu = null;
        out.skyBackgroundAdu = null;
        out.backgroundSigma = null;
        out.brightPixelSignificance = null;
        out.saturationFraction = null;
        out.trailingSeverity = null;
        out.trailingAxis = null;
        out.trailingDirectionPa = null;
        out.cloudProbability = null;
        out.cloudEvent = null;
        // Legacy mirrors were the only background evidence, and they are gone.
        if (!out.background) out.backgroundProvenance = "absent";
        // Keep the summary for its reasons; drop the numbers it carries.
        if (out.background) {
            out.background = {
                ...out.background,
                level: null,
                rms: null,
                gradientXPerPx: null,
                gradientYPerPx: null,
                planeResidualRms: null,
            };
        }
    }
    return out;
}

/** Parse a raw VISION_UPDATE `observation` object, with status-aware nulls. */
export function mapSharedObservation(raw: unknown): SharedObservation | null {
    const obs = record(raw);
    if (!obs) return null;
    const background = mapBackground(obs.background);
    const backgroundAdu = num(obs.background_adu);
    const backgroundProvenance: BackgroundProvenance = background
        ? "current"
        : backgroundAdu !== null
          ? "legacy_unverified"
          : "absent";
    const detection = record(obs.detection);
    // A current payload (it has a background result, or says `detection:
    // null` outright) without detection provenance counted nothing. Legacy
    // payloads have neither key and keep their numbers.
    const detectionSkipped = !detection && (background !== null || "detection" in obs);
    const { gate: saturationGate, thresholdAdu: saturationThresholdAdu } = mapSaturationGate(obs.saturation_gate);
    const saturationGateRan = saturationGate === "applied" || saturationGate === "native_mask_applied";
    const timestamp = str(obs.timestamp) ?? "";
    const parsedTime = timestamp ? Date.parse(timestamp) : NaN;
    return applyScope({
        timestamp,
        timestampMs: Number.isFinite(parsedTime) ? parsedTime : null,
        status: str(obs.status),
        rejectionReasons: strings(obs.rejection_reasons),
        analysisUnavailableReason: str(obs.analysis_unavailable_reason),
        analysisDescriptor: record(obs.analysis_descriptor),
        fqeUnavailableReason: str(obs.fqe_unavailable_reason),
        hfrPx: num(obs.hfr_px),
        hfdPx: num(obs.hfd_px),
        fwhmPx: num(obs.fwhm_px),
        imageFwhmArcsec: num(obs.image_fwhm_arcsec),
        qualityUncertainty: num(obs.quality_uncertainty),
        hfrLogSigma: num(obs.hfr_log_sigma),
        starCount: detectionSkipped ? null : num(obs.star_count),
        starCountUsed: detectionSkipped ? null : num(obs.star_count_used),
        starRejections: detectionSkipped ? null : mapTallies(obs.star_rejections, saturationGateRan),
        gateDiagnostics: mapGateDiagnostics(obs.gate_diagnostics),
        starGatesConfigSha256: str(obs.star_gates_config_sha256),
        saturationGate,
        saturationThresholdAdu,
        fqeHfrPx: num(obs.fqe_hfr_px),
        fqeSigmaLogHfr: num(obs.fqe_sigma_log_hfr),
        fqeStarCount: num(obs.fqe_star_count),
        fqeModelVersion: str(obs.fqe_model_version),
        fqeCalibrated: typeof obs.fqe_calibrated === "boolean" ? obs.fqe_calibrated : null,
        fqePrototype: obs.fqe_prototype === true,
        cloudProbability: num(obs.cloud_probability),
        cloudEvent: str(obs.cloud_event),
        cloudUnavailableReason: str(obs.cloud_unavailable_reason),
        trailingSeverity: str(obs.trailing_unavailable_reason) ? null : num(obs.trailing_severity),
        trailingUnavailableReason: str(obs.trailing_unavailable_reason),
        trailingPolicy: str(obs.trailing_policy),
        trailingAxis: str(obs.trailing_axis),
        trailingDirectionPa: num(obs.trailing_direction_pa),
        background,
        backgroundProvenance,
        backgroundAdu,
        skyBackgroundAdu: num(obs.sky_background_adu) ?? backgroundAdu,
        backgroundSigma: num(obs.background_sigma),
        brightPixelSignificance: num(obs.snr_proxy_median),
        saturationFraction: num(obs.saturation_fraction),
        detectionMethod: detection ? str(detection.method) : null,
        pointingErrorArcmin: num(obs.pointing_error_arcmin),
        wcsResidualArcsec: num(obs.wcs_residual_arcsec),
        observationValid: obs.observation_valid === true,
    });
}

export interface MeasurementDisplay {
    /** The value with units, or "—". */
    text: string;
    /** Why there is no value, or a provenance caveat; `null` when measured. */
    note: string | null;
}

const fmt = (value: number, units: string | null) =>
    `${value.toFixed(value !== 0 && Math.abs(value) < 10 ? 2 : 1)}${units ? ` ${units}` : ""}`;

/** Display text for the frame's background level. */
export function displayBackgroundLevel(obs: SharedObservation): MeasurementDisplay {
    if (obs.backgroundProvenance === "legacy_unverified" && obs.backgroundAdu !== null) {
        return { text: fmt(obs.backgroundAdu, "ADU"), note: "legacy record, unverified" };
    }
    const bg = obs.background;
    if (!bg) return { text: "—", note: "no background estimate" };
    if (bg.level === null) {
        return { text: "—", note: bg.reasons.join(", ") || bg.backendError || "unavailable" };
    }
    const fallback = bg.reasons.includes("fallback_used") ? `fallback from ${bg.requestedMethod}` : null;
    return { text: fmt(bg.level, bg.units), note: fallback };
}

/** Display text for the frame's background noise scale. */
export function displayBackgroundNoise(obs: SharedObservation): MeasurementDisplay {
    if (obs.backgroundProvenance === "legacy_unverified" && obs.backgroundSigma !== null) {
        return { text: fmt(obs.backgroundSigma, "ADU"), note: "legacy record, unverified" };
    }
    const bg = obs.background;
    if (!bg) return { text: "—", note: "no background estimate" };
    if (bg.rms === null) {
        const why = bg.noiseStatus === "unresolved" ? "noise unresolved" : "unavailable";
        return { text: "—", note: [why, ...bg.reasons].join(", ") };
    }
    return { text: fmt(bg.rms, bg.units), note: null };
}

// ── Freshness ────────────────────────────────────────────────────────────

/** An observation is fresh at most this old (plan 4.6; the loop runs at 1 Hz). */
export const VISION_FRESH_MS = 3000;
/** A timestamp this far ahead of the reference is skew, not freshness (as for preview frames). */
export const VISION_FUTURE_TOLERANCE_MS = 1000;

/** Age of the observation by its own timestamp; `null` without one. */
export function observationAgeMs(obs: SharedObservation | null, now: number): number | null {
    return obs && obs.timestampMs !== null ? now - obs.timestampMs : null;
}

export function visionObservationFresh(obs: SharedObservation | null, now: number): boolean {
    const age = observationAgeMs(obs, now);
    return age !== null && age <= VISION_FRESH_MS && age >= -VISION_FUTURE_TOLERANCE_MS;
}

// ── The feed ─────────────────────────────────────────────────────────────

interface VisionFeedState {
    /** The latest parsed observation, however old. */
    latest: SharedObservation | null;
    /** Wall time it arrived. */
    receivedAt: number | null;
}

export const useVisionFeedStore = create<VisionFeedState>(() => ({ latest: null, receivedAt: null }));

let feedRefs = 0;
let feedUnsubscribe: (() => void) | null = null;

/** Hold the app's one VISION_UPDATE subscription (and so the socket). Returns the release. */
export function acquireVisionFeed(socket: DaemonSocket = daemonSocket): () => void {
    feedRefs += 1;
    if (!feedUnsubscribe) {
        feedUnsubscribe = socket.subscribe("VISION_UPDATE", (message) => {
            const observation = mapSharedObservation(message.observation);
            if (observation) useVisionFeedStore.setState({ latest: observation, receivedAt: Date.now() });
        });
    }
    let released = false;
    return () => {
        if (released) return;
        released = true;
        feedRefs -= 1;
        if (feedRefs === 0 && feedUnsubscribe) {
            feedUnsubscribe();
            feedUnsubscribe = null;
        }
    };
}

export interface VisionFeed {
    /** The latest observation while fresh, else `null`: the only thing a value slot may read. */
    observation: SharedObservation | null;
    /** The latest observation however old: meta text only ("last 2.1 px · 6 s ago"). */
    last: SharedObservation | null;
    /** Age of `last` by its own timestamp; `null` without one. */
    ageMs: number | null;
}

/** The vision feed with freshness, on the shared clock. */
export function useVisionFeed(): VisionFeed {
    useEffect(() => acquireVisionFeed(), []);
    const { latest, receivedAt } = useVisionFeedStore();
    const now = useNow();
    return useMemo(() => {
        // The clock ticks once a second; a just-received observation is judged at its arrival.
        const reference = Math.max(now, receivedAt ?? 0);
        return {
            observation: visionObservationFresh(latest, reference) ? latest : null,
            last: latest,
            ageMs: observationAgeMs(latest, reference),
        };
    }, [latest, receivedAt, now]);
}

/** The latest fresh observation, or `null` (replaces hooks/useSharedObs). */
export function useVisionObservation(): SharedObservation | null {
    return useVisionFeed().observation;
}
