import { Link } from "react-router-dom";
import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import { qualityState } from "@/features/observe/inspector/qualityModel";
import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { displayBackgroundLevel, useVisionFeed } from "@/lib/telemetry/visionObservation";
import { cameraIsStreaming } from "./overviewCamera";

export function OverviewMeasurements() {
  const data = useStatusStore((s) => s.data);
  const camera = data?.camera;
  const feed = useVisionFeed();
  const streaming = cameraIsStreaming(camera);
  const { chip, obs } = qualityState(
    feed,
    defaultTelemetrySocketUrl() !== null,
    streaming,
    camera?.latest_frame?.format,
  );
  return (
    <Pane
      title="Measurements"

      bodyClassName="space-y-2 p-3"
      data-region="measurements"
    >
      <StatusChip {...chip} size="md" />
      {obs && obs.status !== "AnalysisUnavailable" && (
        <dl className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
          <div className="flex items-baseline gap-1">
            <dt>HFR</dt>
            <dd className="font-mono">{obs.hfrPx == null ? "—" : `${obs.hfrPx.toFixed(2)} px`}</dd>
          </div>
          <div className="flex items-baseline gap-1">
            <dt>Stars used / detected</dt>
            <dd className="font-mono">
              {obs.starCount === null ? "—" : `${obs.starCountUsed ?? "—"} / ${obs.starCount}`}
            </dd>
          </div>
          <div className="flex items-baseline gap-1">
            <dt>Background</dt>
            <dd className="font-mono">{displayBackgroundLevel(obs).text}</dd>
          </div>
        </dl>
      )}
      <p>
        <Link className="text-link underline underline-offset-2" to="/observe?panel=quality">
          Open Quality
        </Link>
      </p>
    </Pane>
  );
}
