import { useReducer } from "react";
import { useDaemonEvent, type DaemonMessage, type FocusEventType } from "../lib/telemetry/daemonSocket";

export interface FocusSample {
    position: number;
    hfr: number;
    starCount: number;
}

export interface FocusRunState {
    runId: string | null;
    state: string;
    samples: FocusSample[];
    bestPosition: number | null;
    bestHfr: number | null;
    predictions: Array<{ model: string; offset: number; confidence: number }>;
    error: string | null;
}

export const INITIAL_FOCUS_RUN: FocusRunState = {
    runId: null,
    state: "idle",
    samples: [],
    bestPosition: null,
    bestHfr: null,
    predictions: [],
    error: null,
};

/** The FOCUS_* events this run state follows (daemon api/websocket.rs). */
export const FOCUS_RUN_EVENTS: readonly FocusEventType[] = [
    "FOCUS_RUN_STARTED",
    "FOCUS_RUN_STATE_CHANGED",
    "FOCUS_SAMPLE_CAPTURED",
    "FOCUS_PREDICTION_MADE",
    "FOCUS_RUN_CONVERGED",
    "FOCUS_RUN_FAILED",
];

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

/**
 * One FOCUS_* event applied to the run. Pure.
 *
 * Fields are checked rather than cast: a sample without a finite position or
 * HFR is dropped, not plotted at 0. An event carrying another run's id is
 * ignored, so a second run's samples never join this V-curve.
 */
export function reduceFocusRun(prev: FocusRunState, message: DaemonMessage): FocusRunState {
    if (message.type === "FOCUS_RUN_STARTED") {
        return { ...INITIAL_FOCUS_RUN, runId: str(message.run_id), state: "running" };
    }
    const runId = str(message.run_id);
    if (prev.runId !== null && runId !== null && runId !== prev.runId) return prev;
    // Joining mid-run: adopt the run the events belong to.
    const base = prev.runId === null && runId !== null ? { ...prev, runId } : prev;
    switch (message.type) {
        case "FOCUS_RUN_STATE_CHANGED": {
            const state = str(message.new_state);
            return state === null ? prev : { ...base, state };
        }
        case "FOCUS_SAMPLE_CAPTURED": {
            const position = num(message.position);
            const hfr = num(message.hfr);
            const starCount = num(message.star_count);
            if (position === null || hfr === null || starCount === null) return prev;
            return { ...base, samples: [...base.samples, { position, hfr, starCount }] };
        }
        case "FOCUS_PREDICTION_MADE": {
            const model = str(message.model);
            const offset = num(message.predicted_offset);
            const confidence = num(message.confidence);
            if (model === null || offset === null || confidence === null) return prev;
            return { ...base, predictions: [...base.predictions, { model, offset, confidence }] };
        }
        case "FOCUS_RUN_CONVERGED":
            return { ...base, state: "converged", bestPosition: num(message.best_position), bestHfr: num(message.best_hfr) };
        case "FOCUS_RUN_FAILED":
            return { ...base, state: "failed", error: str(message.error) };
        default:
            return prev;
    }
}

/**
 * The focus run as FOCUS_* events describe it, from the shared telemetry
 * socket. The daemon does not publish these events yet (backend ask 2), so
 * this stays idle until it does.
 */
export function useFocusRun(): FocusRunState {
    const [focusState, dispatch] = useReducer(reduceFocusRun, INITIAL_FOCUS_RUN);
    useDaemonEvent(FOCUS_RUN_EVENTS, dispatch);
    return focusState;
}
