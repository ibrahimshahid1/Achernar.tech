import { mapObservation } from "@/lib/status/mapObservation";
import type { StatusView } from "@/lib/status/statusView";
import type { VisionFeed, SharedObservation } from "@/lib/telemetry/visionObservation";

export function spread(value: number | null | undefined, sigma: number | null | undefined) {
  if (value == null || value <= 0 || sigma == null || sigma < 0) return "—";
  const factor = Math.exp(sigma);
  if (!Number.isFinite(value * factor)) return "—";
  return (value / factor).toFixed(2) + "–" + (value * factor).toFixed(2) + " px";
}

// Quality, Overview and future trends must not display the previous camera's
// measurements when status drops or the current stream is preview-only.
export function qualityState(
  feed: VisionFeed,
  direct: boolean,
  streaming: boolean,
  format?: string,
): { chip: StatusView; obs: SharedObservation | null } {
  if (!direct)
    return {
      chip: {
        level: "unsupported",
        label: "Measurements need a direct connection to the daemon. The relay does not carry them.",
      },
      obs: null,
    };
  if (!streaming) return { chip: { level: "unknown", label: "Not analysed" }, obs: null };
  const obs = feed.observation;
  if (!obs && feed.last) return { chip: { level: "stale", label: "Measurement stale", age: feed.ageMs }, obs: null };
  if (obs && /^(m?jpe?g|rgb|bgr|yuv|yuy)/i.test(format ?? "") && obs.status !== "AnalysisUnavailable")
    return { chip: { level: "unknown", label: "Analysis unavailable · preview format" }, obs: null };
  const chip = mapObservation({
    status: obs?.status,
    starCount: obs?.starCount,
    starCountUsed: obs?.starCountUsed,
    reason: obs?.analysisUnavailableReason ?? obs?.rejectionReasons.join(", "),
  });
  return { chip: { ...chip, age: feed.ageMs }, obs };
}
