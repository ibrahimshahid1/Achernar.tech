import type { FocusRunResponse } from "@/api/achernar";
import type { FocusSample } from "@/hooks/useFocusRun";

const ACTIVE_STATES = ["Initializing", "Sweeping", "Measuring", "Evaluating", "Moving", "Settling"] as const;
const TERMINAL_STATES = ["Converged", "Failed", "Aborted"] as const;
type ActiveState = (typeof ACTIVE_STATES)[number];
type TerminalState = (typeof TERMINAL_STATES)[number];
type FocusState = ActiveState | TerminalState | "Idle";

export function isActiveFocusState(state: string): state is ActiveState {
  return (ACTIVE_STATES as readonly string[]).includes(state);
}

export function isTerminalFocusState(state: string): state is TerminalState {
  return (TERMINAL_STATES as readonly string[]).includes(state);
}

export function isFocusState(state: string): state is FocusState {
  return state === "Idle" || isActiveFocusState(state) || isTerminalFocusState(state);
}

const FIT_NAMES = { Parabola: "Parabola", VCurve: "V-curve", Hyperbola: "Hyperbola" } as const;
type FitMethod = keyof typeof FIT_NAMES;

interface FitPositionInterval {
  level: 0.95;
  lower: number;
  upper: number;
}

interface RunFit {
  method: FitMethod;
  position: number;
  hfr: number;
  coefficients: number[];
  positionInterval: FitPositionInterval | null;
}

export interface RunMeasurement extends FocusSample {
  fitHfr: number | null;
}

export interface RejectedMeasurement {
  position: number;
  hfr: number | null;
  starCount: number | null;
  reason: string;
}

export interface FocusRunSnapshot extends FocusRunResponse {
  revision: number;
  state: FocusState;
  startedAt: number | null;
  finishedAt: number | null;
  sweepPositions: number[];
  samples: RunMeasurement[];
  rejected: RejectedMeasurement[];
  fit: RunFit | null;
  failureReason: string | null;
  abortRequested: boolean;
  filter: string | null;
  filterVerified: boolean;
  rig: string | null;
  cameraName: string | null;
  cameraDriver: string | null;
  hfrSource: string | null;
}

function object(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function integer(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value);
}

function measurement(value: unknown): RunMeasurement | null {
  const item = object(value);
  if (
    !item ||
    !integer(item.position) ||
    !finite(item.hfr) ||
    item.hfr <= 0 ||
    !integer(item.star_count) ||
    item.star_count < 0
  ) return null;
  const fitHfr = object(item.fit_hfr)?.hfr;
  return {
    position: item.position,
    hfr: item.hfr,
    starCount: item.star_count,
    fitHfr: finite(fitHfr) && fitHfr > 0 ? fitHfr : null,
  };
}

function rejection(value: unknown): RejectedMeasurement | null {
  const item = object(value);
  if (!item || !integer(item.position) || typeof item.reason !== "string") return null;
  return {
    position: item.position,
    hfr: finite(item.hfr) && item.hfr > 0 ? item.hfr : null,
    starCount: integer(item.star_count) && item.star_count >= 0 ? item.star_count : null,
    reason: item.reason,
  };
}

function parsePositionInterval(value: unknown, optimum: number): FitPositionInterval | null {
  const interval = object(value);
  if (!interval) return null;
  const { level, lower, upper } = interval;
  if (level !== 0.95 || !finite(lower) || !finite(upper) || lower >= upper || lower > optimum || upper < optimum)
    return null;
  return { level, lower, upper };
}

function curveFit(value: unknown): RunFit | null {
  const item = object(value);
  if (!item || !finite(item.optimal_position) || !finite(item.predicted_hfr) || item.predicted_hfr <= 0) return null;
  const method = item.method;
  if (method !== "Parabola" && method !== "VCurve" && method !== "Hyperbola") return null;
  const n = method === "Hyperbola" ? 3 : 4;
  if (!Array.isArray(item.coefficients) || item.coefficients.length !== n || !item.coefficients.every(finite)) return null;
  return {
    method,
    position: item.optimal_position,
    hfr: item.predicted_hfr,
    coefficients: item.coefficients,
    positionInterval: parsePositionInterval(item.position_interval, item.optimal_position),
  };
}

function time(value: unknown): number | null {
  const at = typeof value === "string" ? Date.parse(value) : NaN;
  return Number.isFinite(at) ? at : null;
}

export function parseFocusRun(value: unknown): FocusRunSnapshot | null {
  const run = object(value);
  if (
    !run ||
    !integer(run.revision) ||
    run.revision < 0 ||
    typeof run.state !== "string" ||
    !isFocusState(run.state) ||
    typeof run.run_id !== "string" ||
    (run.state !== "Idle" && !run.run_id) ||
    !integer(run.samples_count) ||
    run.samples_count < 0 ||
    !Array.isArray(run.samples) ||
    !Array.isArray(run.sweep_positions) ||
    !run.sweep_positions.every(integer)
  ) return null;
  const samples = run.samples.map(measurement).filter((sample) => sample !== null);
  return {
    run_id: run.run_id,
    state: run.state,
    revision: run.revision,
    best_position: integer(run.best_position) ? run.best_position : null,
    best_hfr: finite(run.best_hfr) && run.best_hfr > 0 ? run.best_hfr : null,
    samples_count: run.samples_count,
    verified: typeof run.verified === "boolean" ? run.verified : undefined,
    warnings: Array.isArray(run.warnings)
      ? run.warnings.filter((warning): warning is string => typeof warning === "string")
      : undefined,
    startedAt: time(run.started_at),
    finishedAt: time(run.finished_at),
    sweepPositions: run.sweep_positions,
    samples,
    rejected: Array.isArray(run.rejected_samples)
      ? run.rejected_samples.map(rejection).filter((sample) => sample !== null)
      : [],
    fit: curveFit(run.fit),
    failureReason: typeof run.failure_reason === "string" ? run.failure_reason : null,
    abortRequested: run.abort_requested === true,
    filter: typeof run.filter_name === "string" ? run.filter_name : null,
    filterVerified: run.filter_verified === true,
    rig: typeof run.rig_id === "string" ? run.rig_id : null,
    cameraName: typeof run.camera_name === "string" ? run.camera_name : null,
    cameraDriver: typeof run.camera_driver === "string" ? run.camera_driver : null,
    hfrSource: typeof run.hfr_source === "string" ? run.hfr_source : null,
  };
}

export function parseFocusHistory(value: unknown): FocusRunSnapshot[] {
  if (!Array.isArray(value)) return [];
  return value.map(parseFocusRun).filter((run): run is FocusRunSnapshot => run !== null && isTerminalFocusState(run.state));
}

/** Evaluate the daemon's reported model using the coefficient layouts in classical_focus_solver.rs. */
export function fitHfrAt(fit: RunFit, position: number): number {
  const [a, b, c, d] = fit.coefficients;
  switch (fit.method) {
    case "Parabola": {
      const offset = position - d;
      return a * offset ** 2 + b * offset + c;
    }
    case "VCurve":
      return position <= fit.position ? a * position + b : c * position + d;
    case "Hyperbola":
      return Math.hypot(a, b * (position - c));
  }
}

export function fitLabel(fit: RunFit): string {
  return FIT_NAMES[fit.method];
}

/** RB-2 checks the curve across distinct focuser positions. Repeated exposures
 * at one position contribute its median classical HFR, as in the daemon fit.
 * The star count comes from the median exposure, or the lower count of the
 * middle pair when both exposures contribute.
 */
export function representativeFocusSamples(samples: readonly FocusSample[]): FocusSample[] {
  const grouped = new Map<number, FocusSample[]>();
  for (const sample of samples) {
    const group = grouped.get(sample.position);
    if (group) group.push(sample);
    else grouped.set(sample.position, [sample]);
  }
  return Array.from(grouped, ([position, group]) => {
    group.sort((a, b) => a.hfr - b.hfr || a.starCount - b.starCount);
    const low = group[Math.floor((group.length - 1) / 2)];
    const high = group[Math.floor(group.length / 2)];
    return { position, hfr: (low.hfr + high.hfr) / 2, starCount: Math.min(low.starCount, high.starCount) };
  });
}

export function previousFocusRun(run: FocusRunSnapshot, history: FocusRunSnapshot[]): FocusRunSnapshot | undefined {
  if (!run.rig || !run.cameraName || !run.cameraDriver || !run.hfrSource || (run.filter && !run.filterVerified))
    return undefined;
  return [...history].reverse().find((candidate) =>
    candidate.run_id !== run.run_id &&
    candidate.revision < run.revision &&
    candidate.state === "Converged" &&
    candidate.rig === run.rig &&
    candidate.cameraName === run.cameraName &&
    candidate.cameraDriver === run.cameraDriver &&
    candidate.hfrSource === run.hfrSource &&
    candidate.filter === run.filter &&
    (!candidate.filter || candidate.filterVerified) &&
    candidate.samples.length >= 3 &&
    candidate.sweepPositions.some((position) => run.sweepPositions.includes(position)),
  );
}
