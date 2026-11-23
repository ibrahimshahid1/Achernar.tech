import { describe, expect, it } from "vitest";
import { INITIAL_FOCUS_RUN, reduceFocusRun, type FocusRunState } from "./useFocusRun";
import type { DaemonMessage } from "../lib/telemetry/daemonSocket";

// Payloads follow the daemon's WsEvent schema (achernar-daemon api/websocket.rs).
const run = (...messages: DaemonMessage[]): FocusRunState => messages.reduce(reduceFocusRun, INITIAL_FOCUS_RUN);
const started = { type: "FOCUS_RUN_STARTED", run_id: "r1", method: "vcurve" };
const sample = (position: unknown, hfr: unknown, star_count: unknown = 20, run_id = "r1") =>
    ({ type: "FOCUS_SAMPLE_CAPTURED", run_id, position, hfr, star_count });

describe("reduceFocusRun", () => {
    it("starts a run, collects samples and predictions, and converges", () => {
        const state = run(
            started,
            { type: "FOCUS_RUN_STATE_CHANGED", run_id: "r1", old_state: "Initializing", new_state: "Sweeping" },
            sample(1000, 3.2, 18),
            sample(1100, 2.4, 22),
            { type: "FOCUS_PREDICTION_MADE", run_id: "r1", model: "hyperbola", predicted_offset: -40, confidence: 0.8 },
            { type: "FOCUS_RUN_CONVERGED", run_id: "r1", best_position: 1100, best_hfr: 2.4 },
        );
        expect(state).toEqual({
            runId: "r1",
            state: "converged",
            samples: [
                { position: 1000, hfr: 3.2, starCount: 18 },
                { position: 1100, hfr: 2.4, starCount: 22 },
            ],
            bestPosition: 1100,
            bestHfr: 2.4,
            predictions: [{ model: "hyperbola", offset: -40, confidence: 0.8 }],
            error: null,
        });
    });

    it("marks a new run as running and forgets the previous one", () => {
        const state = run(started, sample(1000, 3), { type: "FOCUS_RUN_FAILED", run_id: "r1", error: "too few stars" }, { ...started, run_id: "r2" });
        expect(state).toEqual({ ...INITIAL_FOCUS_RUN, runId: "r2", state: "running" });
    });

    it("records a failure with its reason", () => {
        expect(run(started, { type: "FOCUS_RUN_FAILED", run_id: "r1", error: "focuser lost" })).toMatchObject({ state: "failed", error: "focuser lost" });
    });

    it("drops samples without a finite position, HFR or star count instead of plotting 0", () => {
        const state = run(started, sample(null, 2), sample(1000, undefined), sample(1000, 2, "many"), sample(1000, Number.NaN));
        expect(state.samples).toEqual([]);
    });

    it("ignores events from another run", () => {
        const state = run(started, sample(1000, 3, 20, "r0"), { type: "FOCUS_RUN_STATE_CHANGED", run_id: "r0", new_state: "Failed" });
        expect(state).toMatchObject({ runId: "r1", state: "running", samples: [] });
    });

    it("adopts a run it joined after FOCUS_RUN_STARTED", () => {
        const state = run(sample(1000, 3, 20, "r9"), sample(1100, 2, 20, "r0"));
        expect(state.runId).toBe("r9");
        expect(state.samples).toHaveLength(1);
    });

    it("returns the same state for anything else", () => {
        const before = run(started);
        expect(reduceFocusRun(before, { type: "TELEMETRY_UPDATE" })).toBe(before);
        expect(reduceFocusRun(before, { type: "FOCUS_RUN_STATE_CHANGED", run_id: "r1" })).toBe(before);
    });
});
