import { lazy, Suspense } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import { selectAlertList, useAlertStore, type AlertEntry } from "@/lib/alerts";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { formatNumber } from "@/lib/format";
import { useWindowClass } from "@/lib/layout/useWindowClass";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { ActivitySentence } from "@/shell/ActivitySentence";
import { useSessionFacts } from "@/shell/alertFeed";
import { alertActionPath } from "@/shell/alertActions";
import { localClock } from "@/shell/stop";
import { useAlertState } from "@/shell/useAlertState";
import { useLinkView, useRigTransport } from "@/shell/useShellStatus";
import { devicePath, devices, projectDevice } from "@/features/equipment/rig";
import { appliedExposure, frameSize } from "@/lib/captures/captureReadout";
import { LiveThumbnail } from "./LiveThumbnail";
import { OverviewMeasurements } from "./OverviewMeasurements";
import { cameraIsStreaming } from "./overviewCamera";

const OverviewActivity = lazy(() => import("./OverviewActivity"));
const OverviewAutomation = lazy(() => import("./OverviewAutomation"));

const textLink = "text-link underline underline-offset-2";

function LatestCapture() {
  const latest = useSessionCaptures((s) => s.captures[0]);
  return (
    <div className="min-w-0 space-y-1">
      <h3 className="text-micro uppercase text-fg-secondary">Last capture in this browser session</h3>
      {latest ? (
        <>
          <p className="wrap-anywhere font-mono text-sm">
            #{latest.id.slice(0, 8)} · {frameSize(latest.result)} · {appliedExposure(latest.result.metadata)}
            {typeof latest.result.metadata.iso === "number" && ` · ISO ${formatNumber(latest.result.metadata.iso)}`}
          </p>
          <p className="text-sm text-fg-secondary">
            <time dateTime={new Date(latest.at).toISOString()}>{localClock(latest.at)}</time>
            {" · "}
            {latest.result.assets.length} {latest.result.assets.length === 1 ? "asset" : "assets"}
          </p>
          {latest.result.metadata.warnings?.length ? (
            <StatusChip
              level="caution"
              label={`${latest.result.metadata.warnings.length} capture ${latest.result.metadata.warnings.length === 1 ? "warning" : "warnings"}`}
            />
          ) : null}
          <p>
            <Link to="/observe?panel=capture" className={textLink}>
              View capture
            </Link>
          </p>
        </>
      ) : (
        <p className="text-sm text-fg-secondary">No captures yet.</p>
      )}
    </div>
  );
}

function Session() {
  const camera = useStatusStore((s) => s.data?.camera);
  const cameraStreaming = cameraIsStreaming(camera);
  return (
    <Pane title="Session" bodyClassName="space-y-3 p-3" data-region="session">
      <ActivitySentence className="whitespace-normal" />
      <div
        className={
          cameraStreaming
            ? "grid items-start gap-3 min-[550px]:grid-cols-2 min-[840px]:grid-cols-1 min-[1100px]:grid-cols-2"
            : undefined
        }
      >
        {cameraStreaming && (
          <LiveThumbnail key={camera.connection_id ?? camera.name} sourceFormat={camera.latest_frame?.format} />
        )}
        <LatestCapture />
      </div>
      <Button asChild variant="outline" size="sm">
        <Link to="/observe">Open Observe</Link>
      </Button>
      <p className="text-sm text-fg-secondary min-[600px]:hidden">The rig keeps running when this device sleeps.</p>
    </Pane>
  );
}

function Rig() {
  const data = useStatusStore((s) => s.data);
  const facts = useSessionFacts((s) => s.facts);
  const rig = devices.map((spec) => projectDevice(spec, data, facts));
  const missing = rig.filter((device) => !device.present);
  return (
    <Pane title="Rig" bodyClassName="space-y-2 p-3" data-region="rig">
      {!data ? (
        <p className="text-sm text-fg-secondary">Hardware state unknown.</p>
      ) : (
        <>
          <ul aria-label="Device status" className="divide-y divide-border-subtle">
            {rig
              .filter((device) => device.present)
              .map((device) => (
                <li key={device.kind} data-device={device.kind} className="py-1">
                  <Link
                    className="flex min-h-(--hit-min) flex-wrap items-center justify-between gap-1 rounded-sm py-1 text-sm hover:bg-surface-2"
                    to={devicePath(device.kind)}
                  >
                    <span className="min-w-0 wrap-anywhere">
                      <span className={textLink}>{device.spec.label}</span>
                      {device.block?.name && device.block.name !== device.spec.label && ` · ${device.block.name}`}
                    </span>
                    <span className="flex flex-wrap gap-1">
                      {device.driver === "sim" && <StatusChip level="standby" variant="outline" label="Simulator" />}
                      <StatusChip {...device.view} />
                    </span>
                  </Link>
                </li>
              ))}
          </ul>
          {missing.length > 0 && (
            <p className="text-sm text-fg-secondary" data-slot="overview-missing">
              Not configured · {missing.map((device) => device.spec.label).join(" · ")}
            </p>
          )}
        </>
      )}
      <Link to="/equipment" className={textLink}>
        Open Equipment
      </Link>
    </Pane>
  );
}

function LinkStatus() {
  const view = useLinkView();
  const transport = useRigTransport();
  return (
    <Pane title="Link" bodyClassName="space-y-1 p-3" data-region="link">
      <StatusChip {...view} variant="banner" />
      <p className="text-sm text-fg-secondary">{transport}</p>
      {(view.level === "off" || view.level === "serious") && (
        <p className="text-sm text-fg-secondary">
          No daemon link. Check the daemon or the relay address in{" "}
          <Link className={textLink} to="/settings">
            Settings › Connection
          </Link>
          .
        </p>
      )}
    </Pane>
  );
}

function isActive(item: AlertEntry): boolean {
  return item.state.startsWith("active");
}

function Alerts() {
  const { state, now } = useAlertState();
  const alerts = selectAlertList(state, now).filter(isActive);
  return (
    <Pane title={`Alerts (${alerts.length})`} bodyClassName="p-3" data-region="alerts">
      {alerts.length === 0 ? (
        <p className="text-sm text-fg-secondary">No active alerts.</p>
      ) : (
        <ul className="divide-y divide-border-subtle">
          {alerts.map((alert) => (
            <li key={alert.key} className="space-y-1 py-2 first:pt-0 last:pb-0">
              <StatusChip level={alert.severity} label={alert.title} since={alert.since} now={now} />
              {alert.evidence && <p className="wrap-anywhere text-sm text-fg-secondary">{alert.evidence}</p>}
              <div className="flex flex-wrap items-center gap-2">
                {alert.state === "active-unacknowledged" ? (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => useAlertStore.getState().acknowledge(alert.key)}
                  >
                    Acknowledge
                  </Button>
                ) : (
                  <span className="text-sm text-fg-secondary">Acknowledged</span>
                )}
                {alert.shelf && <span className="text-sm text-fg-secondary">Shelved</span>}
                {alert.action && (
                  <Link className={textLink} to={alertActionPath(alert.action.id)}>
                    {alert.action.label}
                  </Link>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </Pane>
  );
}

export default function OverviewPage() {
  const { width, compactHeight } = useWindowClass();
  const stacked = compactHeight || width === "compact" || width === "medium";
  const hasAlerts = useAlertStore((store) => Object.values(store.entries).some(isActive));

  const activity = (
    <Suspense
      fallback={
        <Pane title="Recent activity" bodyClassName="p-3">
          <p>Loading activity…</p>
        </Pane>
      }
    >
      <OverviewActivity />
    </Suspense>
  );
  const automation = (
    <Suspense
      fallback={
        <Pane title="Automation" bodyClassName="p-3">
          <p>Checking automation…</p>
        </Pane>
      }
    >
      <OverviewAutomation />
    </Suspense>
  );

  return (
    <div className="h-full min-w-0 overflow-y-auto" data-slot="overview">
      <h1 className="border-b border-border px-3 py-2 text-base font-semibold">Overview</h1>
      {stacked ? (
        <div className="grid min-w-0 gap-px bg-border">
          {hasAlerts && <Alerts key="alerts" />}
          <Session key="session" />
          <Rig key="rig" />
          <OverviewMeasurements key="measurements" />
          {activity}
          <LinkStatus key="link" />
          {!hasAlerts && <Alerts key="alerts" />}
          {automation}
        </div>
      ) : (
        <div className="mx-auto grid max-w-440 grid-cols-[minmax(0,7fr)_minmax(0,5fr)] items-start gap-px bg-border lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <div className="flex min-w-0 flex-col gap-px">
            <Session />
            <OverviewMeasurements />
            {activity}
          </div>
          <div className="flex min-w-0 flex-col gap-px">
            <Rig />
            <LinkStatus />
            <Alerts />
            {automation}
          </div>
        </div>
      )}
    </div>
  );
}
