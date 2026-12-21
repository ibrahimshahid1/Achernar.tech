import { useQuery } from "@tanstack/react-query";
import type { FocusDriftResponse } from "@/api/achernar";
import { env } from "@/env";
import { cocApi } from "@/api/coc";
import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import { useFocusRunStatus } from "@/features/observe/focus/useFocusRunStatus";
import { qualityState } from "@/features/observe/inspector/qualityModel";
import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useVisionFeed } from "@/lib/telemetry/visionObservation";
import { cameraIsStreaming } from "./overviewCamera";

export default function OverviewAutomation() {
  const data = useStatusStore((s) => s.data);
  const focus = useFocusRunStatus();
  const now = useStatusStore((s) => s.now);
  // The drift inspector owns the expensive inference and its audit trail.
  // Overview only shows a recent result already reported by this daemon.
  const drift = useQuery<FocusDriftResponse>({
    queryKey: ["focus-drift", env.daemonApiBase, data?.daemon_id],
    enabled: false,
  });
  const advice =
    data &&
    !drift.isError &&
    now - drift.dataUpdatedAt <= 60_000 &&
    drift.data?.status === "ok" &&
    drift.data.refocus_recommended === true;
  const feed = useVisionFeed();
  const camera = data?.camera;
  const streaming = cameraIsStreaming(camera);
  const { obs } = qualityState(feed, defaultTelemetrySocketUrl() !== null, streaming, camera?.latest_frame?.format);
  const { data: coc, isError } = useQuery({
    queryKey: ["overview", "coc", data?.daemon_id ?? data?.hardware_id],
    enabled: data !== undefined,
    queryFn: async () => {
      const status = await cocApi.status();
      return { shadow: status.shadow_only, enabled: status.enabled };
    },
    retry: false,
    staleTime: 30_000,
    refetchInterval: 30_000,
  });
  const focusManual = data && (!data.focuser?.connected || focus.phase === "ready");
  const focusRunning = focus.phase === "running" && (data || focus.run);
  const shadowCoc = data && !isError && coc?.shadow;
  const shadowFqe = obs?.fqeHfrPx != null;
  return (
    <Pane title="Automation" bodyClassName="space-y-2 p-3" data-region="automation">
      <div className="flex items-baseline gap-2">
        <span className="text-sm text-fg-secondary">Focus</span>
        <StatusChip
          level={focusRunning ? "active" : focusManual ? "standby" : "unknown"}
          label={focusRunning ? "Sweep in progress" : focusManual ? "MANUAL" : "Unknown"}
          detail={focusRunning && focus.run
            ? (focus.run.abortRequested ? "Abort requested" : focus.run.state)
            : !focusManual && !focusRunning ? focus.reason : undefined}
        />
      </div>
      <p className="text-sm text-fg-secondary">
        Advisory ·{" "}
        {advice ? (
          <StatusChip level="caution" variant="outline" label="Refocus advised" />
        ) : data ? (
          "none active"
        ) : (
          "Unknown"
        )}
      </p>
      {shadowCoc && (
        <p className="text-sm">
          Cloud ·{" "}
          <StatusChip variant="outline" level="standby" label="SHADOW" detail={coc.enabled ? "Research" : "Disabled"} />
        </p>
      )}
      {shadowFqe && (
        <p className="text-sm">
          FQE · <StatusChip variant="outline" level="standby" label="SHADOW" />
        </p>
      )}
    </Pane>
  );
}
