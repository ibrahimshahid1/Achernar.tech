import { afterEach, describe, expect, it, vi } from "vitest";
import type { DaemonHandler, DaemonSocket } from "./daemonSocket";
import {
    acquireVisionFeed,
    displayBackgroundLevel,
    displayBackgroundNoise,
    mapSharedObservation,
    measurementScope,
    observationAgeMs,
    useVisionFeedStore,
    visionObservationFresh,
    type SharedObservation,
} from "./visionObservation";
import {
    daemonObservation,
    FIXTURE_TIMESTAMP,
    OBSERVATION_STATUSES,
    withPlaceholderZeros,
} from "./visionObservation.fixtures";

// Shapes follow the daemon's serde output for SharedObservation and
// BackgroundResult (achernar-daemon/src/vision/{shared_observation,background_model}.rs).
const measuredBackground = {
    schema_version: 1,
    method: "legacy_global_clip",
    method_version: 1,
    library: null,
    library_version: null,
    requested_method: "legacy_global_clip",
    config: {},
    config_sha256: "abc",
    level_status: "measured",
    noise_status: "measured",
    reasons: [],
    backend_error: null,
    units: "adu",
    coordinate_frame: "analysis_pixel",
    width: 64,
    height: 64,
    noise_source: "empirical_global_clip",
    support: { total_pixels: 4096, usable_pixels: 4096, clipped_sample_pixels: 4000, masks: {}, saturation_evidence: "unknown" },
    level: 812.4,
    level_definition: "median of ...",
    rms: 9.5,
    rms_definition: "population standard deviation ...",
    mesh: null,
    plane: null,
    plane_unavailable_reason: "no_spatial_model",
    bright_pixel_significance: null,
    saturation_fraction: null,
};

function observation(extra: Record<string, unknown>) {
    return {
        timestamp: "2026-11-09T00:00:00Z",
        status: "Valid",
        rejection_reasons: [],
        hfr_px: 2.1,
        star_count: 12,
        star_count_used: 9,
        cloud_probability: 0.1,
        cloud_event: "None",
        trailing_severity: 0.05,
        observation_valid: true,
        ...extra,
    };
}

describe("mapSharedObservation background contract", () => {
    it("keeps a versioned, measured background", () => {
        const obs = mapSharedObservation(
            observation({ background: measuredBackground, background_adu: 812.4, background_sigma: 9.5 }),
        )!;
        expect(obs.backgroundProvenance).toBe("current");
        expect(obs.background?.level).toBe(812.4);
        // A current payload without detection provenance has no star count.
        expect(obs.starCount).toBeNull();
        const detected = mapSharedObservation(
            observation({ background: measuredBackground, detection: { method: "sep_extract" } }),
        )!;
        expect(detected.starCount).toBe(12);
        expect(detected.detectionMethod).toBe("sep_extract");
        expect(obs.background?.gradientXPerPx).toBeNull();
        expect(displayBackgroundLevel(obs)).toEqual({ text: "812.4 adu", note: null });
        expect(displayBackgroundNoise(obs)).toEqual({ text: "9.50 adu", note: null });
    });

    it("renders an unavailable background as a dash with its reason, never 0", () => {
        const unavailable = {
            ...measuredBackground,
            method: "sep_spatial_mesh",
            requested_method: "sep_spatial_mesh",
            level_status: "unavailable",
            noise_status: "unavailable",
            reasons: ["frame_smaller_than_mesh_grid"],
            level: null,
            rms: null,
        };
        const obs = mapSharedObservation(
            observation({
                status: "BackgroundUnavailable",
                hfr_px: null,
                background: unavailable,
                background_adu: null,
                background_sigma: null,
                saturation_fraction: null,
                trailing_severity: 0,
                trailing_unavailable_reason: "background_unavailable",
            }),
        )!;
        expect(obs.backgroundAdu).toBeNull();
        expect(obs.backgroundSigma).toBeNull();
        expect(obs.saturationFraction).toBeNull();
        expect(obs.trailingSeverity).toBeNull();
        // Detection did not run: no star count, not a count of 0.
        expect(obs.starCount).toBeNull();
        expect(displayBackgroundLevel(obs)).toEqual({ text: "—", note: "frame_smaller_than_mesh_grid" });
        expect(displayBackgroundNoise(obs).text).toBe("—");
    });

    it("shows a measured level with unresolved noise without inventing a sigma", () => {
        const plateau = {
            ...measuredBackground,
            noise_status: "unresolved",
            reasons: ["zero_empirical_scatter"],
            level: 100,
            // Even if a producer sent a number, the status decides.
            rms: 0,
        };
        const obs = mapSharedObservation(observation({ background: plateau, background_adu: 100 }))!;
        expect(obs.background?.rms).toBeNull();
        expect(displayBackgroundLevel(obs).text).toBe("100.0 adu");
        expect(displayBackgroundNoise(obs)).toEqual({ text: "—", note: "noise unresolved, zero_empirical_scatter" });
    });

    it("labels a configured legacy fallback", () => {
        const fallback = {
            ...measuredBackground,
            requested_method: "sep_spatial_mesh",
            reasons: ["fallback_used", "backend_failure"],
        };
        const obs = mapSharedObservation(observation({ background: fallback }))!;
        expect(displayBackgroundLevel(obs).note).toBe("fallback from sep_spatial_mesh");
    });

    it("reads a pre-contract payload as legacy-unverified, keeping its stored numbers", () => {
        const obs = mapSharedObservation(
            observation({ background_adu: 0, sky_background_adu: 0, background_sigma: 0, snr_proxy_median: 0 }),
        )!;
        expect(obs.backgroundProvenance).toBe("legacy_unverified");
        expect(obs.backgroundAdu).toBe(0);
        expect(obs.starCount).toBe(12);
        expect(displayBackgroundLevel(obs)).toEqual({ text: "0.0 ADU", note: "legacy record, unverified" });
    });

    it("treats a payload without any background as absent rather than zero", () => {
        const obs = mapSharedObservation(observation({}))!;
        expect(obs.backgroundProvenance).toBe("absent");
        expect(obs.backgroundAdu).toBeNull();
        expect(displayBackgroundLevel(obs)).toEqual({ text: "—", note: "no background estimate" });
    });

    it("maps the v2 star-gate fields and defaults the new tally on older payloads", () => {
        const old = mapSharedObservation(observation({ star_rejections: { blended: 2 } }))!;
        expect(old.starRejections?.blended).toBe(2);
        // A tally the payload does not carry was not counted: null, not 0 (plan 4.6).
        expect(old.starRejections?.invalid_noise_support).toBeNull();
        expect(old.gateDiagnostics).toBeNull();
        expect(old.starGatesConfigSha256).toBeNull();
        expect(old.cloudUnavailableReason).toBeNull();

        const v2 = mapSharedObservation(
            observation({
                star_rejections: { invalid_noise_support: 3 },
                gate_diagnostics: { annulus_exempt: 2, regrouped_accepted: 1 },
                star_gates_config_sha256: "77034b3d",
                cloud_probability: null,
                cloud_unavailable_reason: "partial_detection_area",
            }),
        )!;
        expect(v2.starRejections?.invalid_noise_support).toBe(3);
        expect(v2.gateDiagnostics).toEqual({ annulus_exempt: 2, regrouped_accepted: 1 });
        expect(v2.starGatesConfigSha256).toBe("77034b3d");
        expect(v2.cloudProbability).toBeNull();
        expect(v2.cloudUnavailableReason).toBe("partial_detection_area");
    });

    it("labels FQE prototype predictions and defaults the flag off", () => {
        const shadow = mapSharedObservation(observation({ fqe_hfr_px: 2.1 }))!;
        expect(shadow.fqePrototype).toBe(false);

        const prototype = mapSharedObservation(
            observation({
                fqe_hfr_px: 2.1,
                fqe_star_count: 9,
                fqe_model_version: "1.1.0",
                fqe_calibrated: false,
                fqe_prototype: true,
            }),
        )!;
        expect(prototype.fqePrototype).toBe(true);
        expect(prototype.fqeHfrPx).toBe(2.1);
        expect(prototype.fqeModelVersion).toBe("1.1.0");
        expect(prototype.fqeCalibrated).toBe(false);
        expect(mapSharedObservation(observation({ fqe_prototype: "yes" }))!.fqePrototype).toBe(false);
    });

    it("rejects non-objects", () => {
        expect(mapSharedObservation(null)).toBeNull();
        expect(mapSharedObservation("x")).toBeNull();
    });
});

/** Paths of every number in a parsed observation: what could reach a value slot. */
function numericLeaves(value: unknown, path = ""): string[] {
    if (typeof value === "number") return [path];
    if (value !== null && typeof value === "object") {
        return Object.entries(value).flatMap(([key, child]) => numericLeaves(child, path ? `${path}.${key}` : key));
    }
    return [];
}

const parse = (raw: Record<string, unknown>) => mapSharedObservation(raw)!;

describe("status-aware placeholder nulls (plan 4.6)", () => {
    it.each([
        ["Valid", { frameStats: true, counts: true, widths: true }],
        ["NoUsableStars", { frameStats: true, counts: true, widths: false }],
        ["NoSources", { frameStats: true, counts: true, widths: false }],
        ["DetectionUnavailable", { frameStats: true, counts: false, widths: false }],
        ["BackgroundUnavailable", { frameStats: true, counts: false, widths: false }],
        ["EmptyFrame", { frameStats: false, counts: false, widths: false }],
        ["AnalysisUnavailable", { frameStats: false, counts: false, widths: false }],
        ["SomethingNew", { frameStats: false, counts: false, widths: false }],
        [null, { frameStats: false, counts: false, widths: false }],
    ])("scopes %s", (status, scope) => {
        expect(measurementScope(status)).toEqual(scope);
    });

    it.each(OBSERVATION_STATUSES)("applies the table to a daemon-shaped %s observation", (status) => {
        const obs = parse(daemonObservation(status));
        const scope = measurementScope(status);
        expect(obs.status).toBe(status);
        expect(obs.timestampMs).toBe(Date.parse(FIXTURE_TIMESTAMP));
        if (!scope.widths) {
            expect([obs.hfrPx, obs.hfdPx, obs.fwhmPx, obs.hfrLogSigma, obs.fqeHfrPx]).toEqual([null, null, null, null, null]);
        }
        if (!scope.counts) {
            expect([obs.starCount, obs.starCountUsed, obs.starRejections, obs.gateDiagnostics]).toEqual([null, null, null, null]);
        }
        if (!scope.frameStats) {
            expect(numericLeaves(obs)).toEqual(["timestampMs"]);
        }
    });

    it("keeps every measurement of a Valid observation", () => {
        const obs = parse(daemonObservation("Valid"));
        expect(obs.hfrPx).toBe(2.1);
        expect(obs.hfdPx).toBe(4.2);
        expect(obs.starCount).toBe(14);
        expect(obs.starCountUsed).toBe(9);
        expect(obs.starRejections).toMatchObject({ saturated: 1, low_snr: 3, blended: 1, edge_truncated: 0 });
        expect(obs.gateDiagnostics).toEqual({ annulus_exempt: 0, regrouped_accepted: 1 });
        expect(obs.saturationGate).toBe("applied");
        expect(obs.saturationThresholdAdu).toBe(16000);
        expect(obs.background?.level).toBe(812.4);
        expect(obs.background?.gradientXPerPx).toBe(0.012);
        expect(obs.backgroundAdu).toBe(812.4);
        expect(obs.brightPixelSignificance).toBe(6.2);
        expect(obs.cloudProbability).toBe(0.08);
        expect(obs.cloudEvent).toBe("None");
        expect(obs.trailingSeverity).toBe(0.05);
        expect(obs.detectionMethod).toBe("sep_extract");
    });

    it("keeps the real zero star count of NoSources, but no width", () => {
        const obs = parse(daemonObservation("NoSources", { hfr_px: 0 }));
        expect(obs.starCount).toBe(0);
        expect(obs.starCountUsed).toBe(0);
        expect(obs.starRejections?.low_snr).toBe(0);
        expect(obs.hfrPx).toBeNull();
        expect(obs.cloudProbability).toBe(0.91);
        expect(obs.cloudEvent).toBe("CloudDetected");
        expect(displayBackgroundLevel(obs).text).toBe("812.4 adu");
    });

    it("keeps NoUsableStars counts and nulls its widths", () => {
        const obs = parse(daemonObservation("NoUsableStars", { hfr_px: 0, hfd_px: 0 }));
        expect(obs.starCount).toBe(6);
        expect(obs.starCountUsed).toBe(0);
        expect(obs.starRejections?.saturated).toBe(2);
        expect([obs.hfrPx, obs.hfdPx]).toEqual([null, null]);
    });

    it("does not count stars when detection did not run, even with a measured background", () => {
        const obs = parse(daemonObservation("DetectionUnavailable"));
        expect(obs.background?.level).toBe(812.4);
        expect(obs.backgroundAdu).toBe(812.4);
        expect(obs.starCount).toBeNull();
        expect(obs.starRejections).toBeNull();
        expect(obs.cloudProbability).toBeNull();
        expect(obs.trailingSeverity).toBeNull();
    });

    it("nulls the saturated tally unless the saturation gate ran", () => {
        const withGate = (gate: unknown) =>
            parse(daemonObservation("Valid", { saturation_gate: gate })).starRejections?.saturated;
        expect(withGate({ Applied: { threshold_adu: 16000 } })).toBe(1);
        expect(withGate("NativeMaskApplied")).toBe(1);
        expect(withGate("NotPerformed")).toBeNull();
        expect(withGate(undefined)).toBeNull();
        // The other tallies do not depend on that gate.
        expect(parse(daemonObservation("Valid", { saturation_gate: "NotPerformed" })).starRejections?.low_snr).toBe(3);
    });

    it("keeps nothing measured for a missing or unknown status", () => {
        for (const status of [undefined, "SomethingNew"]) {
            const obs = parse(daemonObservation("Valid", { status }));
            expect(obs.hfrPx).toBeNull();
            expect(obs.starCount).toBeNull();
            expect(obs.backgroundAdu).toBeNull();
            expect(obs.background?.level).toBeNull();
            expect(obs.background?.reasons).toEqual([]);
        }
    });

    describe("S5(d): AnalysisUnavailable and EmptyFrame with placeholder zeros", () => {
        it.each(["AnalysisUnavailable", "EmptyFrame"] as const)("%s shows no number at all", (status) => {
            const obs = parse(withPlaceholderZeros(daemonObservation(status)));
            expect(numericLeaves(obs)).toEqual(["timestampMs"]);
            expect(obs.backgroundProvenance).toBe("absent");
            expect(displayBackgroundLevel(obs)).toEqual({ text: "—", note: "no background estimate" });
            expect(displayBackgroundNoise(obs).text).toBe("—");
        });

        it("keeps the daemon's reason verbatim", () => {
            const obs = parse(withPlaceholderZeros(daemonObservation("AnalysisUnavailable")));
            expect(obs.analysisUnavailableReason).toBe(
                "Communication error: Legacy SourceImage pixels have an unqualified decode domain (A04)",
            );
            expect(obs.fqeUnavailableReason).toBe("FQE disabled: scientific analysis is unavailable");
            expect(obs.rejectionReasons).toEqual(["UnqualifiedPixelDomain"]);
            expect(obs.observationValid).toBe(false);
        });
    });
});

describe("vision observation freshness", () => {
    const at = Date.parse(FIXTURE_TIMESTAMP);
    const obs = parse(daemonObservation("Valid"));

    it("is fresh up to 3 s after its own timestamp", () => {
        expect(observationAgeMs(obs, at + 2500)).toBe(2500);
        expect(visionObservationFresh(obs, at)).toBe(true);
        expect(visionObservationFresh(obs, at + 3000)).toBe(true);
        expect(visionObservationFresh(obs, at + 3001)).toBe(false);
    });

    it("treats a timestamp more than 1 s ahead as skew, not freshness", () => {
        expect(visionObservationFresh(obs, at - 1000)).toBe(true);
        expect(visionObservationFresh(obs, at - 1001)).toBe(false);
    });

    it("is never fresh without an observation or a readable timestamp", () => {
        expect(visionObservationFresh(null, at)).toBe(false);
        const untimed = parse(daemonObservation("Valid", { timestamp: "not a time" }));
        expect(untimed.timestampMs).toBeNull();
        expect(observationAgeMs(untimed, at)).toBeNull();
        expect(visionObservationFresh(untimed, at)).toBe(false);
    });
});

describe("vision feed", () => {
    function fakeSocket() {
        const handlers = new Map<string, Set<DaemonHandler>>();
        const subscribe = vi.fn((type: string, handler: DaemonHandler) => {
            const set = handlers.get(type) ?? new Set<DaemonHandler>();
            handlers.set(type, set);
            set.add(handler);
            return () => {
                set.delete(handler);
            };
        });
        const socket: DaemonSocket = {
            subscribe,
            acquire: () => () => {},
            getSnapshot: () => ({ phase: "open", url: null, lastMessageAt: null, failedAttempts: 0, retryAt: null }),
            onSnapshot: () => () => {},
        };
        const emit = (message: { type: string; [key: string]: unknown }) =>
            handlers.get(message.type)?.forEach((handler) => handler(message));
        const listening = () => handlers.get("VISION_UPDATE")?.size ?? 0;
        return { socket, subscribe, emit, listening };
    }

    afterEach(() => useVisionFeedStore.setState({ latest: null, receivedAt: null }));

    it("shares one VISION_UPDATE subscription and publishes parsed observations", () => {
        const { socket, subscribe, emit, listening } = fakeSocket();
        const releaseA = acquireVisionFeed(socket);
        const releaseB = acquireVisionFeed(socket);
        expect(subscribe).toHaveBeenCalledTimes(1);

        emit({ type: "VISION_UPDATE", observation: withPlaceholderZeros(daemonObservation("AnalysisUnavailable")) });
        const latest: SharedObservation | null = useVisionFeedStore.getState().latest;
        expect(latest?.status).toBe("AnalysisUnavailable");
        expect(latest?.starCount).toBeNull();
        expect(useVisionFeedStore.getState().receivedAt).not.toBeNull();

        // A payload without an observation object changes nothing.
        emit({ type: "VISION_UPDATE", observation: "garbage" });
        expect(useVisionFeedStore.getState().latest).toBe(latest);

        releaseA();
        releaseA();
        expect(listening()).toBe(1);
        releaseB();
        expect(listening()).toBe(0);
    });
});
