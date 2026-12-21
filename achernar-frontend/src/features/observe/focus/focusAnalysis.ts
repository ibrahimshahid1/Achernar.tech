/*
 * The measurement chip of the visual focus assist (plan 6.1.9, 6.1.12).
 *
 * Preview-only cameras (the R50's MJPEG live view) are never measured: the
 * daemon reports `AnalysisUnavailable` with a reason, shown verbatim as an
 * Unknown chip. Without a measurement connection (relay only) the chip says
 * so as Unsupported. A measured stream (Valid and friends) gets the measured
 * assist in M6; M4 shows its chip and the loupe.
 */

import { mapObservation } from "@/lib/status/mapObservation";
import type { StatusView } from "@/lib/status/statusView";
import type { SharedObservation } from "@/lib/telemetry/visionObservation";

export const MEASUREMENTS_NEED_DIRECT = "Measurements need a direct connection to the daemon";

export const FOCUS_GUIDANCE =
  "Focus by eye at 400% on a bright star. Measured focus on this camera needs short RAW captures (planned: section 8.8, ask 1).";

export interface FocusAnalysisInput {
  /** The telemetry socket is reachable from this page (plan 4.6). */
  reachable: boolean;
  /** The latest observation while fresh. */
  observation: SharedObservation | null;
  /** The latest observation however old, and its age. */
  last: SharedObservation | null;
  ageMs: number | null;
}

export interface FocusAnalysis {
  chip: StatusView;
  /** The stream is measured: the measured assist applies (M6). */
  measured: boolean;
}

const MEASURED = new Set(["Valid", "NoUsableStars", "NoSources", "EmptyFrame", "BackgroundUnavailable", "DetectionUnavailable"]);

export function focusAnalysis(input: FocusAnalysisInput): FocusAnalysis {
  if (!input.reachable) {
    return { chip: { level: "unsupported", label: MEASUREMENTS_NEED_DIRECT }, measured: false };
  }
  const obs = input.observation;
  if (!obs && input.last) {
    return { chip: { level: "stale", label: "Measurement stale", age: input.ageMs }, measured: false };
  }
  const chip = mapObservation({
    status: obs?.status ?? null,
    starCount: obs?.starCount,
    starCountUsed: obs?.starCountUsed,
    reason: obs?.analysisUnavailableReason,
  });
  return { chip, measured: obs !== null && MEASURED.has(obs.status ?? "") };
}
