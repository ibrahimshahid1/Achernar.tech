/*
 * The vision feed's verdict for the focus assist (plan 6.1.9): reachability
 * of the telemetry socket (plan 4.6) plus the latest observation.
 */

import { useMemo } from "react";
import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useVisionFeed } from "@/lib/telemetry/visionObservation";
import { focusAnalysis, type FocusAnalysis } from "./focusAnalysis";

export function useFocusAnalysis(): FocusAnalysis {
  const reachable = useMemo(() => defaultTelemetrySocketUrl() !== null, []);
  const feed = useVisionFeed();
  return focusAnalysis({ reachable, observation: feed.observation, last: feed.last, ageMs: feed.ageMs });
}
