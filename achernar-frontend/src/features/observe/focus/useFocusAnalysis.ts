import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useVisionFeed } from "@/lib/telemetry/visionObservation";
import { qualityState } from "../inspector/qualityModel";
import { focusAnalysis } from "./focusAnalysis";

export function useFocusAnalysis() {
  const camera = useStatusStore((s) => s.data?.camera);
  const feed = useVisionFeed();
  const direct = defaultTelemetrySocketUrl() !== null;
  const { chip, obs } = qualityState(feed, direct, camera?.streaming === true, camera?.latest_frame?.format);
  const { measured } = focusAnalysis({ reachable: direct, ...feed, observation: obs });
  return { chip, measured, observation: obs };
}
