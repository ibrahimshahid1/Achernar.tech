/*
 * The Observe inspector's Camera tab (redesign plan 6.1.4, 6.1.12, S16).
 *
 * Self-contained: it reads the descriptor (lib/camera/cameraSession), the
 * capability context and the driver report itself. The Observe page renders
 * it inside its inspector Tabs at 260 to 440 px; rows go to two columns from
 * 360 px (container queries).
 *
 * - Header: camera name, driver label and index, the short connection id
 *   (copyable), link and activity chips, the Simulator chip for `sim`.
 * - Reconnect required: Serious "Stream state uncertain: reconnect required"
 *   with `last_error` and [Reconnect].
 * - Live view: format select, Start / Stop live view, the gphoto2 hint.
 * - Controls: generated from `descriptor.controls`, grouped, with the
 *   readback age and [Re-read].
 * No disconnect control: device lifecycle lives in Equipment.
 *
 * Everything below the gate is keyed by `connection_id`, so a new connection
 * starts from a clean state (docs/camera-control-api.md).
 */

import { useId, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { CamFormat, CameraDescriptor, DriverCapabilityReport } from "@/api/achernar";
import { CapabilityGate } from "@/components/instrument/CapabilityGate";
import { CommandButton, ConfirmResendDialog } from "@/components/instrument/CommandButton";
import { ControlField } from "@/components/instrument/ControlField";
import { controlLabel, controlValueText } from "@/components/instrument/controlFieldModel";
import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import {
  startLiveView,
  stopLiveView,
  useCameraDescriptor,
  useDriverCapabilities,
  useSelectedFormat,
  type CameraSession,
} from "@/lib/camera/cameraSession";
import { canSetParameter, canStartLiveView, canStopLiveView, linkReason, REASONS, type CapabilityContext } from "@/lib/capabilities";
import { isTerminal, useCommandStore } from "@/lib/commands/lifecycle";
import { useReconnectStore } from "@/lib/commands/reconnect";
import { MIDDOT } from "@/lib/format";
import { cameraActivityFromStatus, mapCameraActivity, mapSimulator, RECONNECT_REQUIRED_LABEL } from "@/lib/status/mapCamera";
import { mapDeviceHealth } from "@/lib/status/mapDeviceLink";
import type { StatusView } from "@/lib/status/statusView";
import { useNow } from "@/lib/telemetry/statusStore";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { inFlightRecord } from "@/components/instrument/commandRecordModel";
import { CameraGate } from "./CameraGate";
import {
  canReconnect,
  COLLAPSED_GROUPS,
  CONTROLS_LOADING,
  driverLabel,
  FORMAT_LOCKED,
  formatOptionLabel,
  formatOptionReason,
  GPHOTO2_LIVE_VIEW_HINT,
  GROUP_TITLE,
  NO_CONTROLS,
  readbackLine,
  shortConnectionId,
} from "./cameraTabModel";
import { CopyValue } from "@/components/instrument/CopyValue";
import { RECONNECT_ACTIONS, reconnectCamera } from "./reconnect";
import { useCameraControls, type CameraControls } from "./useCameraControls";
import { useInFlightCommand, useLatestCommand } from "./useLatestCommand";

const LIVE_VIEW_ACTIONS = ["camera.start_stream", "camera.stop_stream"] as const;
const SET_ACTIONS = ["camera.set_parameter"] as const;

export function CameraTab() {
  const session = useCameraDescriptor();
  const drivers = useDriverCapabilities();
  const ctx = useCapabilityContext({ camera: session.descriptor, drivers });
  const [shownAt] = useState(() => Date.now());
  return (
    <div data-slot="camera-tab" className="@container flex h-full min-h-0 min-w-0 flex-col overflow-y-auto bg-surface-1 text-fg">
      <CameraGate ctx={ctx} since={shownAt}>
        <CameraTabBody key={ctx.camera?.connectionId ?? "?"} session={session} ctx={ctx} drivers={drivers} shownAt={shownAt} />
      </CameraGate>
    </div>
  );
}

interface BodyProps {
  session: CameraSession;
  ctx: CapabilityContext;
  drivers: DriverCapabilityReport | null;
  shownAt: number;
}

function CameraTabBody({ session, ctx, drivers, shownAt }: BodyProps) {
  const camera = ctx.status?.camera ?? null;
  const descriptor = session.descriptor;
  const driverId = camera?.driver_id ?? descriptor?.driver_id ?? null;
  const deviceIndex = camera?.device_index ?? descriptor?.device_index ?? null;
  const reconnectRequired = ctx.camera?.reconnectRequired === true;

  return (
    <>
      <CameraHeader ctx={ctx} descriptor={descriptor} drivers={drivers} driverId={driverId} deviceIndex={deviceIndex} hideActivity={reconnectRequired} />
      {reconnectRequired ? <ReconnectRequired ctx={ctx} driverId={driverId} deviceIndex={deviceIndex} /> : null}
      {descriptor ? (
        <>
          <LiveViewSection ctx={ctx} descriptor={descriptor} driverId={driverId} />
          <ControlsSection ctx={ctx} session={session} shownAt={shownAt} />
        </>
      ) : (
        <DescriptorState session={session} />
      )}
    </>
  );
}

// ── Header ───────────────────────────────────────────────────────────────

interface HeaderProps {
  ctx: CapabilityContext;
  descriptor: CameraDescriptor | null;
  drivers: DriverCapabilityReport | null;
  driverId: string | null;
  deviceIndex: number | null;
  /** The reconnect banner says it instead. */
  hideActivity: boolean;
}

function CameraHeader({ ctx, descriptor, drivers, driverId, deviceIndex, hideActivity }: HeaderProps) {
  const camera = ctx.status?.camera ?? null;
  const name = camera?.name ?? descriptor?.name ?? "Camera";
  const connectionId = ctx.camera?.connectionId ?? null;
  const capture = useInFlightCommand("camera.capture", "camera");
  const asked = typeof capture?.payload.exposure === "number" ? capture.payload.exposure : null;

  const health = ctx.status?.device_health?.camera;
  const link: StatusView = health ? mapDeviceHealth(health, { wasConnected: true, deviceLabel: "Camera" }) : { level: "standby", label: "Connected" };
  const activity = camera ? mapCameraActivity(cameraActivityFromStatus(camera), { exposureSeconds: asked ?? camera.exposure_s ?? null }) : null;
  const simulator = mapSimulator(driverId);
  const driver = driverLabel(drivers, driverId);
  const where = [driver, deviceIndex !== null ? `#${deviceIndex}` : null].filter(Boolean).join(` ${MIDDOT} `);

  return (
    <Pane title={name} headingLevel={3} className="shrink-0">
      <div className="flex flex-col gap-1 px-2 py-2">
        {where ? <p className="text-sm text-fg-secondary">{where}</p> : null}
        {connectionId ? (
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-sm">
            <span className="text-fg-secondary">Connection</span>
            <CopyValue label="Connection id" value={connectionId} short={shortConnectionId(connectionId)} className="min-w-0 flex-1" />
          </div>
        ) : null}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <StatusChip {...link} />
          {activity && !hideActivity ? <StatusChip {...activity} /> : null}
          {simulator ? <StatusChip {...simulator} variant="outline" /> : null}
        </div>
      </div>
    </Pane>
  );
}

// ── Reconnect required ───────────────────────────────────────────────────

function ReconnectRequired({ ctx, driverId, deviceIndex }: { ctx: CapabilityContext; driverId: string | null; deviceIndex: number | null }) {
  const rejection = useReconnectStore((s) => s.rejection);
  const busy = useCommandStore((s) => inFlightRecord(s, "equipment.disconnect", "camera") !== null || inFlightRecord(s, "equipment.connect", "camera") !== null);
  const detail = ctx.camera?.lastError ?? rejection?.message ?? undefined;
  return (
    <section aria-label="Reconnect required" className="flex shrink-0 flex-col gap-2 border-b border-border-subtle px-2 py-2">
      <StatusChip variant="banner" size="md" level="serious" label={RECONNECT_REQUIRED_LABEL} detail={detail} />
      <CommandButton
        action="equipment.disconnect"
        label="Reconnect"
        payload={{ equipment_type: "camera" }}
        capability={canReconnect(ctx, driverId, busy)}
        run={(confirmed) => reconnectCamera(driverId ?? "", deviceIndex, confirmed)}
        statusActions={RECONNECT_ACTIONS}
      />
    </section>
  );
}

// ── Descriptor not loaded ────────────────────────────────────────────────

function DescriptorState({ session }: { session: CameraSession }) {
  if (session.phase === "busy" || session.phase === "error") {
    return (
      <div data-slot="descriptor-state" className="px-2 py-2">
        <StatusChip level="caution" label={session.error ?? CONTROLS_LOADING} />
      </div>
    );
  }
  return (
    <p data-slot="descriptor-state" className="px-2 py-2 text-sm text-fg-secondary">
      {CONTROLS_LOADING}
    </p>
  );
}

// ── Live view ────────────────────────────────────────────────────────────

function LiveViewSection({ ctx, descriptor, driverId }: { ctx: CapabilityContext; descriptor: CameraDescriptor; driverId: string | null }) {
  const client = useQueryClient();
  const selected = useSelectedFormat(descriptor);
  const [since] = useState(() => Date.now());
  const streaming = ctx.camera?.streaming === true;
  const starting = useInFlightCommand("camera.start_stream", "camera");
  const lock = streaming ? FORMAT_LOCKED : starting ? REASONS.duplicate : null;
  const connectionId = descriptor.connection_id;

  return (
    <Pane title="Live view" headingLevel={3} className="shrink-0">
      <div className="flex flex-col gap-2 px-2 py-2">
        <FormatSelect formats={descriptor.formats} value={selected.index} onSelect={selected.select} lock={lock} driverId={driverId} />
        {streaming ? (
          <CommandButton
            key="stop"
            action="camera.stop_stream"
            label="Stop live view"
            capability={canStopLiveView(ctx)}
            run={(confirmed) => stopLiveView(client, connectionId, { confirmed })}
            statusActions={LIVE_VIEW_ACTIONS}
            statusSince={since}
          />
        ) : (
          <CommandButton
            key="start"
            action="camera.start_stream"
            label="Start live view"
            variant="default"
            payload={{ format_index: selected.index }}
            capability={canStartLiveView(ctx, selected.format)}
            run={(confirmed) => startLiveView(client, connectionId, selected.index ?? 0, { confirmed })}
            statusActions={LIVE_VIEW_ACTIONS}
            statusSince={since}
          />
        )}
        {driverId === "gphoto2" ? <p className="text-sm text-fg-secondary">{GPHOTO2_LIVE_VIEW_HINT}</p> : null}
      </div>
    </Pane>
  );
}

interface FormatSelectProps {
  formats: readonly CamFormat[];
  value: number | null;
  onSelect: (index: number) => void;
  lock: string | null;
  driverId: string | null;
}

function FormatSelect({ formats, value, onSelect, lock, driverId }: FormatSelectProps) {
  const labelId = useId();
  if (formats.length === 0) {
    return <p className="text-sm text-fg-tertiary">This camera reports no acquisition formats.</p>;
  }
  const current = formats.find((format) => format.index === value);
  return (
    <div className="grid grid-cols-1 gap-x-3 gap-y-1 @min-[360px]:grid-cols-[minmax(0,1fr)_minmax(0,4fr)] @min-[360px]:items-start">
      <span id={labelId} className="text-sm text-fg-secondary @min-[360px]:leading-(--control-h)">Format</span>
      <CapabilityGate requires={lock ? { ok: false, reason: lock } : { ok: true }} className="items-stretch">
        {({ disabled, reasonId }) => (
          <Select value={value === null ? undefined : String(value)} disabled={disabled} onValueChange={(next) => onSelect(Number(next))}>
            <SelectTrigger aria-labelledby={labelId} aria-describedby={reasonId} className="w-full min-w-0 rounded-sm">
              <SelectValue placeholder="—">{current ? formatOptionLabel(current, driverId) : undefined}</SelectValue>
            </SelectTrigger>
            <SelectContent>
              {formats.map((format) => {
                const reason = formatOptionReason(format);
                return (
                  <SelectItem key={format.index} value={String(format.index)} disabled={reason !== null}>
                    <span className="flex flex-col items-start">
                      <span>{formatOptionLabel(format, driverId)}</span>
                      {reason ? <span className="text-xs text-fg-tertiary">{reason}</span> : null}
                    </span>
                  </SelectItem>
                );
              })}
            </SelectContent>
          </Select>
        )}
      </CapabilityGate>
    </div>
  );
}

// ── Controls ─────────────────────────────────────────────────────────────

function ControlsSection({ ctx, session, shownAt }: { ctx: CapabilityContext; session: CameraSession; shownAt: number }) {
  const controls = useCameraControls(session);
  const now = useNow();
  const anyWrite = useInFlightCommand("camera.set_parameter");
  const rereadReason = !ctx.linkLive ? linkReason(ctx) : controls.rereadBlocked;
  const pending = controls.pendingResend;
  const blocking = useCommandStore((s) => (pending ? s.records[pending.blockingId] ?? null : null));

  return (
    <Pane title="Controls" headingLevel={3} className="shrink-0">
      <div data-slot="readback" className="flex flex-wrap items-center gap-x-1 gap-y-0.5 border-b border-border-subtle px-2 py-1 text-sm">
        <span className="text-fg-secondary">{`${readbackLine(controls.readAt, now)} ${MIDDOT}`}</span>
        <CapabilityGate requires={rereadReason ? { ok: false, reason: rereadReason } : { ok: true }}>
          <Button type="button" variant="ghost" size="xs" onClick={controls.reread}>
            Re-read
          </Button>
        </CapabilityGate>
      </div>
      {controls.rereadError ? (
        <div className="px-2 py-1">
          <StatusChip level="caution" label={controls.rereadError} />
        </div>
      ) : null}
      {controls.sections.length === 0 ? <p className="px-2 py-2 text-sm text-fg-tertiary">{NO_CONTROLS}</p> : null}
      {controls.sections.map((section) => (
        <Pane
          key={section.group}
          title={GROUP_TITLE[section.group]}
          headingLevel={4}
          collapsible
          defaultCollapsed={COLLAPSED_GROUPS.has(section.group)}
          className="shrink-0"
        >
          {section.controls.map((param) => (
            <ControlRow
              key={param.name}
              ctx={ctx}
              controls={controls}
              param={param}
              since={shownAt}
              otherWrite={anyWrite !== null && anyWrite.target !== `camera:${param.name}`}
            />
          ))}
        </Pane>
      ))}
      <ConfirmResendDialog
        open={pending !== null}
        label={pending ? `${controlLabel(pending.param)} ${controlValueText(pending.param, pending.value)}` : ""}
        blocking={blocking}
        onConfirm={() => {
          if (pending) controls.setControl(pending.param, pending.value, true);
        }}
        onCancel={controls.cancelResend}
      />
    </Pane>
  );
}

interface ControlRowProps {
  ctx: CapabilityContext;
  controls: CameraControls;
  param: CameraDescriptor["controls"][number];
  since: number;
  /** Another control's write is in flight. */
  otherWrite: boolean;
}

function ControlRow({ ctx, controls, param, since, otherWrite }: ControlRowProps) {
  const record = useLatestCommand(SET_ACTIONS, `camera:${param.name}`, since);
  const own = record !== null && !isTerminal(record.state);
  const capability = canSetParameter(ctx, param.name);
  // A change to one control can change another's choices, so writes go one at a time.
  const reason = param.read_only
    ? null
    : own
      ? REASONS.duplicate
      : otherWrite
        ? REASONS.cameraCommandInFlight
        : capability.ok
          ? null
          : capability.reason;
  return (
    <ControlField
      param={param}
      record={record}
      disabledReason={reason}
      onCommit={(value) => controls.setControl(param, value)}
      className="border-b border-border-subtle last:border-b-0"
    />
  );
}
