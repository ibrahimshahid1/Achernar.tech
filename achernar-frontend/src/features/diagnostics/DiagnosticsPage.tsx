import { lazy, Suspense, useMemo } from "react";
import { Link, useLocation } from "react-router-dom";
import { HttpError } from "@/api/http";
import { Button } from "@/components/ui/button";
import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import Activity from "@/features/observe/history/Activity";
import { useViewerHud } from "@/features/observe/viewer/hudStore";
import { deploymentProfile } from "@/lib/deploymentProfile";
import { formatAge, formatNumber, formatTimestamp } from "@/lib/format";
import { usePreviewDiagnostics } from "@/lib/preview/stats";
import { selectedRelayDaemonId } from "@/lib/relaySession";
import { isTauriRuntime } from "@/lib/runtime";
import { refetchStatus, statusRequestScope, useStatusRequestStats, useStatusStore } from "@/lib/telemetry/statusStore";
import { useSessionFacts } from "@/shell/alertFeed";
import { linkView } from "@/shell/statusViews";
import { measurementsSocketUrl } from "@/shell/useAlertFeed";
import { BrowserEnvironment } from "./BrowserEnvironment";
import { DaemonDiagnostics } from "./DaemonDiagnostics";
import { DiscoveryDiagnostics } from "./DiscoveryDiagnostics";
import { EquipmentJournal } from "./EquipmentJournal";
import { Facts } from "./Facts";
import { describeOffset, diagnosticActivityExport, effectiveEndpoints, percentile } from "./diagnosticsModel";

const DesktopDaemon = lazy(() => import("./DesktopDaemon"));

function milliseconds(value: number | null | undefined) {
  return value == null ? null : `${formatNumber(value, { decimals: 1 })}\u202fms`;
}

function LinkDiagnostics({ profile }: { profile: ReturnType<typeof deploymentProfile> }) {
  const status = useStatusStore();
  const facts = useSessionFacts((state) => state.facts);
  const stats = useStatusRequestStats();
  const sample = stats.scope === statusRequestScope(status.transport) ? stats : null;
  const measurements = profile.directDaemonAllowed ? measurementsSocketUrl() : null;
  const timing = useMemo(
    () => ({
      p50: percentile(sample?.durations ?? [], 0.5),
      p95: percentile(sample?.durations ?? [], 0.95),
    }),
    [sample?.durations],
  );
  const error = status.error ?? sample?.lastError;
  const firstGood = sample?.lastSuccessAt ?? facts.lastFreshAt;
  return (
    <div className="grid min-w-0 gap-2">
      <StatusChip {...linkView(status, facts)} />
      <Facts
        items={{
          Profile: profile.label,
          Commands: profile.commands,
          Measurements: measurements ? "Direct daemon WebSocket" : "Unavailable",
          "Last successful status": firstGood
            ? `${formatTimestamp(firstGood)} · ${formatAge(status.now - firstGood)} ago`
            : null,
          "Status latency p50": milliseconds(timing.p50),
          "Status latency p95": milliseconds(timing.p95),
          "Latency samples": sample?.durations.length ?? 0,
          "Last status error": error
            ? `${error instanceof HttpError ? `HTTP ${error.status} · ` : ""}${error.message}`
            : null,
        }}
      />
      <details>
        <summary className="cursor-pointer py-1 font-semibold">Effective endpoints</summary>
        <Facts items={effectiveEndpoints()} />
      </details>
      {profile.insecureLan && (
        <p className="text-sm text-fg-secondary">
          Plain HTTP LAN is for development only. Use the HTTPS proxy for a phone or tablet at the rig.
        </p>
      )}
      {profile.commands === "Django relay" && (
        <p className="text-sm text-fg-secondary">
          The relay cannot return replies after its wait window. Check Activity and the rig before retrying.
        </p>
      )}
      <Button
        variant="outline"
        size="sm"
        className="justify-self-start"
        disabled={status.fetching}
        onClick={() => void refetchStatus()}
      >
        Refresh link
      </Button>
    </div>
  );
}

function ClockDiagnostics() {
  const sample = usePreviewDiagnostics((state) => state.sample);
  return (
    <div className="grid gap-1">
      {sample?.skewMs != null && <StatusChip level="caution" label="Consistent clock skew" />}
      <p>{describeOffset(sample?.offsetMs ?? null)}</p>
      {sample && (
        <p className="text-sm text-fg-secondary">
          {sample.samples} recent frames in the last estimate. Delivery time contributes to the offset.
        </p>
      )}
      <p className="text-sm text-fg-secondary">
        Enable automatic time sync on this device and the rig. Start a preview to update the estimate.
      </p>
    </div>
  );
}

const TRANSPORT = { socket: "Camera WebSocket", snapshot: "Direct snapshots", relay: "Relay snapshots" };

function PreviewDiagnosticsPane() {
  const sample = usePreviewDiagnostics((state) => state.sample);
  const renderer = useViewerHud((state) => state.renderer);
  const now = useStatusStore((state) => state.now);
  return (
    <div className="grid gap-1">
      <Facts
        items={{
          "Last preview transport": sample ? TRANSPORT[sample.transport] : null,
          "Sample age": sample ? formatAge(now - sample.at) : null,
          "Delivered fps": formatNumber(sample?.deliveredFps, { decimals: 1 }),
          "Fresh fps": formatNumber(sample?.freshFps, { decimals: 1 }),
          "Duplicate or older frames rejected": sample?.duplicateOrOlder,
          "Decode p95": milliseconds(sample?.decodeP95),
          "Last Observe renderer": renderer === "webgl2" ? "WebGL2" : renderer === "canvas2d" ? "Canvas2D" : null,
        }}
      />
      <p className="text-sm text-fg-secondary">Stats describe the most recent preview session in this tab.</p>
      <Link to="/observe" className="justify-self-start text-link underline">
        Open Observe
      </Link>
    </div>
  );
}

function ActivityPanel() {
  return (
    <div>
      <p className="px-2 pt-2 text-sm text-fg-secondary">
        JSON includes structured browser activity. Command payloads, results and messages stay in the working session.
      </p>
      <Activity exportRows={diagnosticActivityExport} />
    </div>
  );
}

export function DiagnosticsPage() {
  const { pathname } = useLocation();
  const isActivity = pathname === "/diagnostics/activity";
  const profile = deploymentProfile();
  const tauri = isTauriRuntime();
  return (
    <div className="h-full min-w-0 overflow-y-auto bg-surface-1" data-slot="diagnostics">
      <div className="mx-auto grid max-w-[1120px] gap-2 p-3">
        <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 pb-1">
          <h1 className="text-lg font-semibold">{isActivity ? "Diagnostics activity" : "Diagnostics"}</h1>
          <Link className="text-sm text-link underline" to={isActivity ? "/diagnostics" : "/diagnostics/activity"}>
            {isActivity ? "Back to diagnostics" : "Full activity and equipment journal"}
          </Link>
        </div>
        {isActivity ? (
          <>
            <Pane title="Browser activity" className="border border-border">
              <ActivityPanel />
            </Pane>
            <div className="border border-border">
              <EquipmentJournal />
            </div>
          </>
        ) : (
          <>
            <Pane title="Link" className="border border-border" bodyClassName="p-3">
              <LinkDiagnostics profile={profile} />
            </Pane>
            <Pane title="Clock" className="border border-border" bodyClassName="p-3">
              <ClockDiagnostics />
            </Pane>
            <Pane title="Daemon" className="border border-border" bodyClassName="p-3">
              <DaemonDiagnostics directAllowed={profile.directDaemonAllowed} rigScope={selectedRelayDaemonId() ?? ""} />
            </Pane>
            <Pane title="Discovery" className="border border-border" bodyClassName="p-3">
              <DiscoveryDiagnostics />
            </Pane>
            <Pane title="Preview pipeline" className="border border-border" bodyClassName="p-3">
              <PreviewDiagnosticsPane />
            </Pane>
            <Pane title="Activity" className="border border-border">
              <ActivityPanel />
            </Pane>
            <Pane title="Desktop daemon" className="border border-border" bodyClassName="p-3">
              {tauri ? (
                <Suspense fallback={<p>Loading desktop controls…</p>}>
                  <DesktopDaemon />
                </Suspense>
              ) : (
                <p className="text-fg-secondary">Available in the Tauri desktop app.</p>
              )}
            </Pane>
            <Pane title="Environment" className="border border-border" bodyClassName="p-3">
              <BrowserEnvironment />
            </Pane>
          </>
        )}
      </div>
    </div>
  );
}
