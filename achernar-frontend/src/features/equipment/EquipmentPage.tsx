import { useState } from "react";
import { Link, useParams, useNavigate } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import {
  Camera,
  Telescope,
  Focus,
  Disc3,
  Crosshair,
  Cloud,
  ShieldCheck,
  Plus,
  ArrowLeft,
  Copy,
  Plug,
} from "lucide-react";
import type { DiscoverableEquipment as Kind } from "@/api/achernar";
import { Button } from "@/components/ui/button";
import { CommandButton, CommandStatusChip, latestRecord, StatusChip, CapabilityGate } from "@/components/instrument";
import { useCameraDescriptor } from "@/lib/camera/cameraSession";
import { canScanDevices, linkReason, canAbortExposure } from "@/lib/capabilities";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useSessionFacts } from "@/shell/alertFeed";
import { busyLabels, ageText, yesNo } from "@/lib/equipmentView";
import { cn } from "@/lib/utils";
import { devices, slug, projectDevice, devicePath, type Device } from "./rig";
import { summary } from "./rigDetails";
import { AddDevice } from "./AddDevice";
import { Action, Facts, Section } from "./Controls";
import { rememberConnection, reconnectPayload, forgetConnection } from "./connections";
import { RECONNECT_ACTIONS, reconnectCamera } from "@/features/observe/inspector/reconnect";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { runAction } from "@/lib/commands/runner";
import { EmergencyStop } from "./EmergencyStop";
import { FilterDetail, GuiderDetail, WeatherDetail, SafetyDetail } from "./Auxiliary";
import { RecentEvents } from "./RecentEvents";
import { MountDetail } from "./MountDetail";
import { FocuserDetail } from "./FocuserDetail";
import { CameraDetail } from "./CameraDetail";

const icons: Partial<Record<Kind, typeof Camera>> = {
  camera: Camera,
  mount: Telescope,
  focuser: Focus,
  filter_wheel: Disc3,
  guider: Crosshair,
  weather: Cloud,
  safety_monitor: ShieldCheck,
};
const aborts: Partial<Record<Kind, [string, string]>> = {
  mount: ["mount.abort", "Abort mount motion"],
  focuser: ["focuser.abort", "Halt focuser"],
  filter_wheel: ["filter_wheel.abort", "Abort change"],
  guider: ["guider.stop", "Stop guiding"],
};

export default function EquipmentPage() {
  const { kind: route } = useParams();
  const [adding, add] = useState<Kind | null>(null);
  const facts = useSessionFacts((s) => s.facts);
  const { descriptor } = useCameraDescriptor();
  const ctx = useCapabilityContext({ camera: descriptor });
  const data = ctx.status;
  const all = devices.map((spec) => projectDevice(spec, data, facts));
  const rows = all.filter((d) => d.present);
  const absent = all.filter((d) => !d.present);
  const current = route ? all.find((d) => slug(d.kind) === route) : rows[0];
  const busy = busyLabels(data?.busy);
  const [since] = useState(() => Date.now());
  const transition = useCommandStore((s) =>
    latestRecord(s, ["equipment.connect", "equipment.disconnect"], current?.kind ?? "", since),
  );
  return (
    <div className="flex h-full min-w-0 flex-col bg-surface-1" data-slot="equipment">
      <div className="flex max-h-[38dvh] shrink-0 flex-wrap items-center gap-2 overflow-y-auto border-b border-border px-4 py-2">
        <h1 className="me-auto text-base font-semibold">Equipment</h1>
        <EmergencyStop />
        {transition?.state === "indeterminate" && <CommandStatusChip record={transition} />}
        {busy.length > 0 && <span className="text-sm text-fg-secondary">{busy.join(" · ")}</span>}
        <CapabilityGate requires={canScanDevices(ctx)}>
          <Button variant="outline" onClick={() => add("camera")}>
            <Camera />
            Scan for cameras
          </Button>
        </CapabilityGate>
        <Button disabled={!data} onClick={() => add(absent[0]?.kind ?? "camera")}>
          <Plus />
          Add device
        </Button>
      </div>
      <div className="grid min-h-0 flex-1 min-[840px]:grid-cols-2 min-[1200px]:grid-cols-[minmax(420px,45%)_minmax(0,1fr)]">
        <div
          className={cn(
            "min-w-0 overflow-auto border-e border-border bg-surface-2",
            route && "hidden min-[840px]:block",
          )}
        >
          <h2 className="px-4 py-3 text-xs font-semibold uppercase tracking-wider text-fg-secondary">
            Rig {data && "· " + rows.length + (rows.length === 1 ? " device" : " devices")}
          </h2>
          {!data && <p className="px-4 pb-3">Hardware state unknown · {linkReason(ctx)}</p>}
          {rows.map((d) => {
            const { kind, block, spec, view, driver } = d,
              Icon = icons[kind] ?? Plug;
            const selected = kind === current?.kind;
            const index = kind === "camera" ? data?.camera?.device_index : null;
            return (
              <div
                data-device={kind}
                key={kind}
                className={cn("border-t border-border-subtle", selected && "bg-selection")}
              >
                <Link
                  to={devicePath(kind)}
                  aria-current={selected ? "page" : undefined}
                  className="flex min-h-11 items-center gap-3 px-4 py-1 hover:bg-surface-3 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring"
                >
                  <Icon aria-hidden className="size-5 shrink-0 text-fg-secondary" />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-baseline gap-x-2">
                      <strong>{spec.label}</strong>
                      <span className="text-sm text-fg-secondary wrap-anywhere">{block?.name}</span>
                    </div>
                    <div className="text-xs text-fg-secondary wrap-anywhere">
                      {data
                        ? [
                            driver && driver + (index != null ? " #" + index : ""),
                            d.lost ? d.error : summary(kind, data, descriptor),
                          ]
                            .filter(Boolean)
                            .join(" · ")
                        : "—"}
                    </div>
                  </div>
                  <div className="flex max-w-[45%] flex-col items-end">
                    {driver === "sim" && <StatusChip level="standby" label="Simulator" variant="outline" />}
                    <StatusChip level={view.level} label={view.label} />
                  </div>
                </Link>
                {(d.lost || (kind === "camera" && ctx.camera?.reconnectRequired)) && (
                  <div className="px-4 pb-2">
                    <Reconnect device={d} add={add} />
                  </div>
                )}
              </div>
            );
          })}
          {data && absent.length > 0 && (
            <div className="flex items-center gap-2 border-y border-border-subtle px-4 py-3 text-sm text-fg-secondary">
              <span className="flex-1">Not configured: {absent.map((d) => d.spec.label).join(" · ")}</span>
              <Button variant="ghost" onClick={() => add(absent[0].kind)}>
                Add
              </Button>
            </div>
          )}
          {data && absent.some((device) => device.kind === "safety_monitor") && (
            <Link to={devicePath("safety_monitor")} className="m-4 inline-block text-sm text-link underline">
              Safety supervisor
            </Link>
          )}
          <Link to="/diagnostics/activity" className="m-4 inline-block text-sm text-link underline">
            Equipment journal
          </Link>
        </div>
        <div key={route} className={cn("min-w-0 overflow-auto px-4 py-3", !route && "hidden min-[840px]:block")}>
          <Link to="/equipment" className="mb-3 flex items-center gap-1 text-link min-[840px]:hidden">
            <ArrowLeft className="size-4" />
            Rig
          </Link>
          {current ? (
            <Detail key={current.kind + current.id} device={current} add={add} />
          ) : (
            <div className="grid h-full place-content-center justify-items-center gap-3 text-center text-fg-secondary">
              <Plug aria-hidden className="size-8" />
              <p>
                {route ? "Unknown device type" : data ? "Add a device to see its controls." : "Waiting for the daemon"}
              </p>
            </div>
          )}
        </div>
      </div>
      {adding && <AddDevice initial={adding} close={() => add(null)} />}
    </div>
  );
}

type DeviceProps = { device: Device; add: (k: Kind) => void };
function Reconnect({ device: d, add }: DeviceProps) {
  const ctx = useCapabilityContext();
  const data = ctx.status;
  if (!data) return null;
  const payload = reconnectPayload(d.kind, data);
  const camera = data.camera;
  if (!d.lost && camera?.driver_id && !payload && ["gphoto2", "asi", "svb", "toup", "uvc"].includes(camera.driver_id)) {
    return (
      <Action
        action="equipment.disconnect"
        label="Reconnect"
        target="camera"
        statusActions={RECONNECT_ACTIONS}
        run={(confirmed) => reconnectCamera(camera.driver_id!, camera.device_index ?? null, confirmed)}
      />
    );
  }
  if (!payload)
    return (
      <Button variant="outline" onClick={() => add(d.kind)}>
        Reconnect
      </Button>
    );
  const connect = (confirmed: boolean) => runAction("equipment.connect", { payload, confirmed });
  return (
    <Action
      action={d.lost ? "equipment.connect" : "equipment.disconnect"}
      target={d.kind}
      statusActions={RECONNECT_ACTIONS}
      label="Reconnect"
      run={(confirmed) => {
        const reconnect = () => {
          const h = connect(confirmed);
          if (h.ok)
            void h.done.then((r) => {
              if (r.state.startsWith("verified")) rememberConnection(d.kind, payload, useStatusStore.getState().data);
            });
          return h;
        };
        if (d.lost) return reconnect();
        const h = runAction("equipment.disconnect", { payload: { equipment_type: d.kind }, confirmed });
        if (h.ok)
          void h.done.then((r) => {
            if (r.state.startsWith("verified")) reconnect();
          });
        return h;
      }}
    />
  );
}
function Detail({ device: d, add }: DeviceProps) {
  const { kind, block, driver, id, health, view } = d;
  const { descriptor } = useCameraDescriptor();
  const ctx = useCapabilityContext({ camera: descriptor });
  const data = ctx.status;
  const client = useQueryClient(),
    navigate = useNavigate();
  const [copied, setCopied] = useState(false);
  const now = useStatusStore((s) => s.now);
  const abort = d.present ? aborts[kind] : undefined;
  const recent = useCommandStore((s) => latestRecord(s, ["equipment.connect", "equipment.disconnect"], kind, 0));
  const guide = data?.guiding ?? data?.guider;
  const exposing = ctx.camera?.exposing;
  if (data && !d.present)
    return (
      <div className="mx-auto grid max-w-3xl gap-3 wrap-anywhere">
        <h2 className="text-lg font-semibold">{d.spec.label} · Not configured</h2>
        <Button className="justify-self-start" onClick={() => add(kind)}>
          Add {d.spec.label}
        </Button>
        {kind === "safety_monitor" && <SafetyDetail data={data} />}
      </div>
    );
  return (
    <div className="mx-auto grid max-w-3xl gap-2 wrap-anywhere">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="me-auto text-lg font-semibold">{block?.name ?? d.spec.label}</h2>
        <StatusChip level={view.level} label={view.label} />
        {data && (
          <StatusChip
            level="standby"
            label={block?.qualification?.state === "qualified" ? "Qualified" : "Unqualified"}
            variant="outline"
          />
        )}
      </div>
      {data ? (
        <div className="flex flex-wrap items-center gap-2 text-sm text-fg-secondary">
          {driver} {kind === "camera" && data.camera?.device_index != null && " · index " + data.camera.device_index}
          {id && (
            <>
              <span className="font-mono">· {id.slice(0, 12)}</span>
              <Button
                variant="ghost"
                size="xs"
                onClick={() =>
                  void navigator.clipboard
                    ?.writeText(id)
                    .then(() => setCopied(true))
                    .catch(() => setCopied(false))
                }
              >
                <Copy />
                {copied ? "Copied" : "Copy ID"}
              </Button>
            </>
          )}
        </div>
      ) : (
        <p>Hardware state unknown · {linkReason(ctx)}</p>
      )}
      {recent?.state === "verified-late" && !d.lost && !!block?.connected && <CommandStatusChip record={recent} />}
      {d.error && <p className="text-sm text-fg-secondary">{d.error}</p>}
      {abort && <CommandButton action={abort[0]} label={abort[1]} variant="destructive" />}
      {kind === "camera" && exposing && data?.camera?.operation_id && (
        <CommandButton
          action="camera.abort_exposure"
          label="Abort exposure"
          payload={{ capture_id: data.camera.operation_id }}
          capability={canAbortExposure(ctx)}
          variant="destructive"
        />
      )}
      {data && (
        <>
          {(d.lost || (kind === "camera" && ctx.camera?.reconnectRequired)) && (
            <div className="min-[840px]:hidden">
              <Reconnect device={d} add={add} />
            </div>
          )}
          {!d.lost && kind === "camera" && <CameraDetail />}
          {!d.lost && kind === "mount" && data.mount?.connected && (
            <MountDetail mount={data.mount} camera={!!data.camera?.connected} />
          )}
          {!d.lost && kind === "focuser" && data.focuser?.connected && (
            <FocuserDetail
              focuser={data.focuser}
              busy={!!(data.busy?.exposing || data.busy?.filter_changing || data.busy?.autofocus)}
            />
          )}
          {!d.lost && kind === "filter_wheel" && data.filter_wheel?.connected && (
            <FilterDetail
              wheel={data.filter_wheel}
              busy={
                !!(
                  data.busy?.exposing ||
                  data.busy?.filter_changing ||
                  data.busy?.autofocus ||
                  data.focuser?.moving ||
                  data.focuser?.settling
                )
              }
            />
          )}
          {!d.lost && kind === "guider" && guide?.connected && (
            <GuiderDetail guider={guide} busy={!!(data.busy?.exposing || data.busy?.dithering)} />
          )}
          {!d.lost && kind === "weather" && data.weather?.connected && <WeatherDetail weather={data.weather} />}
          {kind === "safety_monitor" && <SafetyDetail data={data} />}
          <RecentEvents kind={kind} rig={JSON.stringify([data.daemon_id, data.hardware_id])} />
          <Section title="Health">
            <Facts
              rows={{
                Link: health?.state ?? health?.status,
                Checked: health?.last_checked_at ? ageText(now - Date.parse(health.last_checked_at)) : "—",
                "Probe supported": yesNo(health?.probe_supported),
                "Last error": d.error,
              }}
            />
          </Section>
          <Action
            action="equipment.disconnect"
            label="Disconnect"
            payload={{ equipment_type: kind }}
            confirmation={
              kind === "camera" && (exposing || ["processing", "downloading"].includes(data.camera?.status ?? ""))
                ? "Disconnecting now abandons the exposure in progress."
                : undefined
            }
            onSettled={(r) => {
              if (r.state.startsWith("verified")) {
                forgetConnection(kind);
                useSessionFacts.setState(({ facts }) => {
                  const connected = { ...facts.connected },
                    activity = { ...facts.activity },
                    configured = { ...facts.configured };
                  delete connected[kind];
                  delete activity[kind];
                  delete configured[kind];
                  return { facts: { ...facts, connected, activity, configured } };
                });
                void client.invalidateQueries({ queryKey: ["drivers"] });
                navigate("/equipment");
              }
            }}
          />
        </>
      )}
    </div>
  );
}
