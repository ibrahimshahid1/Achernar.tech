/*
 * Classical measurement outcome (redesign plan 4.3, observation row; 4.6;
 * daemon `vision/quality.rs` `QualityStatus`).
 *
 * The status is taken as a plain string so this module does not depend on
 * where the observation parser lives. `AnalysisUnavailable` is the permanent
 * state on preview formats (the R50's JPEG live view); its reason is shown
 * verbatim and it is Unknown, not a fault.
 */

import { formatNumber, isDisplayable } from "@/lib/format";
import { withReason, type StatusView } from "./statusView";

export const OBSERVATION_STATUSES = [
  "Valid",
  "EmptyFrame",
  "AnalysisUnavailable",
  "NoSources",
  "NoUsableStars",
  // In the daemon, not in the plan's table: detection could not run.
  "BackgroundUnavailable",
  "DetectionUnavailable",
] as const;
export type ObservationStatus = (typeof OBSERVATION_STATUSES)[number];

export interface ObservationInput {
  /** `SharedObservation.status`, or `null` when there is no observation. */
  status: ObservationStatus | (string & {}) | null | undefined;
  /** Stars detected (`star_count`). Only meaningful when detection ran. */
  starCount?: number | null;
  /** Stars that produced a finite HFR (`star_count_used`). */
  starCountUsed?: number | null;
  /** The daemon's reason (`analysis_unavailable_reason`, or the background/detection reason). */
  reason?: string | null;
}

function stars(n: number): string {
  return `${formatNumber(n)} ${n === 1 ? "star" : "stars"}`;
}

export function mapObservation(input: ObservationInput): StatusView {
  switch (input.status) {
    case "Valid":
      return isDisplayable(input.starCountUsed)
        ? { level: "normal", label: "Valid", detail: `${stars(input.starCountUsed)} used` }
        : { level: "normal", label: "Valid" };
    case "EmptyFrame":
      return { level: "caution", label: "Empty frame" };
    case "AnalysisUnavailable":
      return { level: "unknown", label: withReason("Analysis unavailable", input.reason) };
    case "NoSources":
      return { level: "caution", label: "No sources" };
    case "NoUsableStars":
      return {
        level: "caution",
        label: isDisplayable(input.starCount) ? `No usable stars (${formatNumber(input.starCount)} detected)` : "No usable stars",
      };
    case "BackgroundUnavailable":
      return { level: "unknown", label: withReason("Background unavailable", input.reason) };
    case "DetectionUnavailable":
      return { level: "unknown", label: withReason("Detection unavailable", input.reason) };
    case null:
    case undefined:
      return { level: "unknown", label: "Not analysed" };
    default:
      return { level: "unknown", label: `Observation status not recognised: ${input.status}` };
  }
}
