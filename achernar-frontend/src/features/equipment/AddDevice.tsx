import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { DiscoveryReport, DiscoverableEquipment as Kind, DriverCapability } from "@/api/achernar";
import { devices, devicePath } from "./rig";
import {
  driversFor,
  hardwareChoices,
  hardwareConnectPayload,
  manualConnectPayload,
  endpointError,
  transportFor,
  discoverySummary,
  hardwareConnectionKey,
  deviceBlock,
  type TransportFields,
  type DeviceKindSpec,
} from "@/components/hardwareDeviceSelection";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { useDriverCapabilities } from "@/lib/camera/cameraSession";
import { canConnectCamera, canScanDevices, type CapabilityContext } from "@/lib/capabilities";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useNavigate } from "react-router-dom";
import { Action, Choice, Field, Section } from "./Controls";
import { rememberConnection } from "./connections";

export function AddDevice({ initial, close }: { initial: Kind; close: () => void }) {
  const [kind, setKind] = useState(initial);
  const client = useQueryClient();
  const drivers = useDriverCapabilities();
  const ctx = useCapabilityContext({ drivers });
  const spec = devices.find((s) => s.kind === kind)!;
  const key = hardwareConnectionKey(ctx.status, ctx.linkLive);
  const [endpoint, setEndpoint] = useState("");
  return (
    <Sheet
      open
      onOpenChange={(open) => {
        if (!open) close();
      }}
    >
      <SheetContent className="w-full gap-0 sm:max-w-md">
        <SheetHeader>
          <SheetTitle>Add device</SheetTitle>
          <SheetDescription>Choose a device type, then query a server or select a driver.</SheetDescription>
        </SheetHeader>
        <div className="grid min-w-0 gap-3 overflow-auto px-4 pb-6">
          <Choice
            label="Device type"
            value={kind}
            set={(s) => setKind(s as Kind)}
            options={Object.fromEntries(devices.map((s) => [s.kind, s.label]))}
          />
          {deviceBlock(ctx.status, spec)?.connected ? (
            <>
              <p>{spec.label} connected. Disconnect it before adding another.</p>
              {kind === "camera" && ctx.camera?.reconnectRequired && (
                <Action
                  action="equipment.disconnect"
                  label="Disconnect to reconnect"
                  payload={{ equipment_type: kind }}
                  onSettled={() => void client.invalidateQueries({ queryKey: ["drivers"] })}
                />
              )}
            </>
          ) : (
            <div key={kind + key} className="grid min-w-0 gap-2">
              {spec.discovery === "alpaca" && (
                <Field label="Alpaca server URL" value={endpoint} set={setEndpoint} placeholder="http://host:port" />
              )}
              <DeviceForm key={endpoint} {...{ spec, ctx, endpoint, close }} />
            </div>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}

function DeviceForm({
  spec,
  ctx,
  endpoint,
  close,
}: {
  spec: DeviceKindSpec;
  ctx: CapabilityContext;
  endpoint: string;
  close: () => void;
}) {
  const { kind } = spec;
  const camera = kind === "camera";
  const [report, setReport] = useState<DiscoveryReport | null>(null);
  const [manual, choose] = useState("");
  const [fields, setFields] = useState<TransportFields>({});
  const navigate = useNavigate(),
    client = useQueryClient();
  const drivers = driversFor(ctx.drivers, kind);
  const driver = drivers.find((d) => d.id === manual);
  const error = endpointError(endpoint);
  const selection = driver && buildManual(kind, driver, { ...fields, url: camera ? fields.url : endpoint });
  const choices = hardwareChoices(kind, report);
  const probes = camera ? report?.probes : report?.device_probes?.filter((p) => p.equipment_type === kind);
  const scanReason = camera
    ? undefined
    : (error ?? (!endpoint.trim() ? "Enter a server URL to query Alpaca." : undefined));
  const connect = (payload: Record<string, unknown>, label: string, reason?: string) => (
    <Action
      action="equipment.connect"
      label={label}
      payload={payload}
      reason={reason}
      capability={camera ? canConnectCamera(ctx, String(payload.driver)) : undefined}
      onSettled={(record) => {
        if (record.state !== "verified" && record.state !== "verified-late") return;
        rememberConnection(kind, payload, useStatusStore.getState().data);
        void client.invalidateQueries({ queryKey: ["drivers"] });
        close();
        navigate(devicePath(kind));
      }}
    />
  );
  return (
    <>
      {spec.discovery !== "none" && (
        <Section title={camera ? "Local camera bus" : "Alpaca discovery"}>
          <Action
            action="equipment.discover"
            label={camera ? "Scan camera bus" : "Query Alpaca server"}
            payload={{ equipment_type: kind, ...(camera ? {} : { driver: "alpaca", option: endpoint.trim() }) }}
            reason={scanReason}
            capability={camera ? canScanDevices(ctx) : undefined}
            getOptions={() => {
              setReport(null);
              return {};
            }}
            onSettled={(r) => {
              const next = r.result as unknown as DiscoveryReport | null;
              if (next && Array.isArray(next.probes) && Array.isArray(next.cameras)) setReport(next);
            }}
          />
          {report && (
            <>
              <p className="text-sm text-fg-secondary">
                {choices.length && !camera
                  ? "Reported by server, not verified present"
                  : discoverySummary(kind, report)}
              </p>
              {choices.map((c) => (
                <div className="grid gap-1 rounded-md border border-border bg-surface-2 p-3 wrap-anywhere" key={c.key}>
                  <strong>{c.name}</strong>
                  <span className="text-sm text-fg-secondary">
                    {c.driverLabel} · #{c.index} · {c.option}
                  </span>
                  {connect(hardwareConnectPayload(kind, c), "Connect")}
                </div>
              ))}
              <details>
                <summary>Probe results</summary>
                {probes?.map((p, i) => (
                  <p key={i}>
                    {p.driver_label ?? p.driver_id} · {p.status} {p.detail}
                  </p>
                ))}
                {report.notes?.map((n) => (
                  <p key={n}>{n}</p>
                ))}
              </details>
            </>
          )}
        </Section>
      )}
      <Section title={spec.discovery === "none" ? "Connect by address" : "Manual connection"}>
        {drivers.length === 0 && <p>No driver information available.</p>}
        {drivers.map((d) => (
          <div className="flex flex-wrap items-center gap-2" key={d.id}>
            <Button
              variant={manual === d.id ? "default" : "outline"}
              disabled={!d.enabled || !d.compiled}
              aria-pressed={manual === d.id}
              onClick={() => {
                choose(d.id);
                setFields({});
              }}
            >
              {d.label}
            </Button>
            <span className="min-w-0 flex-1 text-sm text-fg-secondary wrap-anywhere">
              {!d.compiled
                ? "Not compiled in this build"
                : !d.enabled
                  ? d.reason
                  : d.qualification === "qualified"
                    ? "Qualified"
                    : "Unqualified"}
            </span>
          </div>
        ))}
        {driver && selection && (
          <div className="grid gap-2 pt-2" key={driver.id}>
            {driver.option_hint && <p className="text-sm text-fg-secondary">{driver.option_hint}</p>}
            {manual === "alpaca" && camera && (
              <Field
                label="Alpaca camera URL"
                value={fields.url ?? ""}
                set={(url) => setFields({ ...fields, url })}
                placeholder="http://host:port"
              />
            )}
            {manual === "alpaca" ? (
              <Field
                label={camera ? "Camera index" : "Device number"}
                placeholder="0"
                value={fields.deviceNumber ?? ""}
                set={(deviceNumber) => setFields({ ...fields, deviceNumber })}
              />
            ) : ["indi", "phd2"].includes(manual) ? (
              <>
                <Field
                  label="Host"
                  placeholder="localhost"
                  value={fields.host ?? ""}
                  set={(host) => setFields({ ...fields, host })}
                />
                <Field
                  label="Port"
                  placeholder={manual === "phd2" ? "4400" : "7624"}
                  value={fields.port ?? ""}
                  set={(port) => setFields({ ...fields, port })}
                />
                {manual === "indi" && (
                  <Field
                    label="Device name"
                    value={fields.device ?? ""}
                    set={(device) => setFields({ ...fields, device })}
                  />
                )}
              </>
            ) : (
              driver.option_hint && (
                <Field label="Driver option" value={fields.option ?? ""} set={(option) => setFields({ option })} />
              )
            )}
            {connect(selection.payload ?? {}, "Connect manually", selection.error)}
          </div>
        )}
      </Section>
    </>
  );
}

// OLS enumerates cameras at the base URL. Its index is separate from the URL,
// unlike the native Alpaca driver addresses used by mount, focuser and sensors.
function buildManual(kind: Kind, driver: DriverCapability, fields: TransportFields) {
  const result = manualConnectPayload(kind, driver, fields);
  if (result.payload && kind === "camera" && transportFor(driver) === "alpaca") {
    result.payload.option = fields.url?.trim().replace(/\/+$/, "");
    result.payload.index = Number(fields.deviceNumber?.trim() || "0");
  }
  return result;
}
