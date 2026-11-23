/*
 * Focus drift estimator and its advice (redesign plan 4.3, drift row; 6.4.5;
 * daemon `api/focus.rs` `get_drift_prediction`).
 *
 * The estimator and the refocus advice fail for unrelated reasons, so they are
 * two chips. Nothing in this build calls `record_drift_measurement`, so
 * `uninitialized` never resolves by observing (plan section 0, row 23) and the
 * daemon's "run one or two more" detail is not shown; `ok` happens only with
 * a model restored from a saved snapshot.
 */

import { formatNumber, isDisplayable } from "@/lib/format";
import { reasonText, withReason, type StatusView } from "./statusView";

/** `advice` in an `ok` response (`AdviceStatus`, serde tag "status"). */
export type DriftAdvice =
  | { status: "available"; threshold_steps?: number; source?: string }
  | { status: "not_initialized" }
  | { status: "threshold_unknown" };

/** The fields of `GET /focus/drift` the chips read. */
export interface DriftResponse {
  status: "disabled" | "uninitialized" | "unavailable" | "ok" | (string & {});
  detail?: string | null;
  update_count?: number | null;
  advice?: DriftAdvice | null;
  refocus_recommended?: boolean | null;
  advice_detail?: string | null;
}

export function mapDrift(drift: Pick<DriftResponse, "status" | "detail" | "update_count">): StatusView {
  switch (drift.status) {
    case "disabled":
      return { level: "off", label: "Disabled in configuration" };
    case "uninitialized":
      return { level: "off", label: "Not learning: this build does not feed autofocus results to the estimator" };
    case "unavailable":
      return { level: "unknown", label: withReason("Unavailable", drift.detail) };
    case "ok": {
      const n = drift.update_count;
      const detail = isDisplayable(n)
        ? `restored model, ${formatNumber(n)} ${n === 1 ? "update" : "updates"}`
        : "restored model";
      return { level: "normal", label: "Estimating", detail };
    }
    default:
      return { level: "unknown", label: `Drift status not recognised: ${drift.status}` };
  }
}

/**
 * The advice chip. `null` when there is no estimate to advise on (any status
 * but `ok`): the estimator chip already says why.
 */
export function mapDriftAdvice(drift: DriftResponse): StatusView | null {
  if (drift.status !== "ok") return null;
  if (drift.advice?.status === "available") {
    if (drift.refocus_recommended === true) return { level: "caution", label: "Refocus advised" };
    if (drift.refocus_recommended === false) return { level: "normal", label: "No refocus advised" };
  }
  const why = reasonText(drift.advice_detail);
  return { level: "unknown", label: withReason("Advice unavailable", why) };
}
