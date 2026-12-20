/*
 * What the operator can do right now, and why not (redesign plan 4.1, 4.5,
 * 6.1.4-6.1.12, 6.9, 7.3).
 *
 * A `CapabilityContext` gathers every fact a control's enabled state depends
 * on: the fresh daemon status, the camera descriptor, the driver report, the
 * command transport and registry, the commands still in flight and the
 * operator's preferences. Each predicate answers `{ ok: true }` or
 * `{ ok: false, reason }`, where the reason is the visible text a disabled
 * control carries (plan 4.8, "Disabled with a reason").
 *
 * Ordinary hardware commands are gated in this order: a transport, a fresh
 * link, the remote-control interlock, the daemon's registry, the device's own
 * state, then the duplicate block (4.5 rule 2). Abort-class actions skip all
 * of it (4.5 rule 3): only a missing transport, or fresh status showing the
 * device disconnected, disables them. Unknown or stale status keeps them
 * enabled.
 *
 * Everything here is pure except `currentCommandTransport`, which reads the
 * runtime configuration once for the caller that builds the context.
 */

import { usesDjangoRelay } from "../api/achernar";
import type { CameraDescriptor, CamFormat, CommandSpec, DriverCapabilityReport } from "../api/achernar";
import type { EquipmentState } from "../types/achernar";
import { actionRegistry } from "./commands/registry";
import { formatDuration } from "./format/time";

export type Capability = { ok: true } | { ok: false; reason: string };

const OK: Capability = { ok: true };

function no(reason: string): Capability {
  return { ok: false, reason };
}

/** How commands leave this page. The link chip calls these "Direct" and "Via relay" (plan 4.3). */
export type CommandTransport = "direct" | "relay";

/**
 * A command record that has not reached a terminal state. The lifecycle store
 * (`lib/commands/lifecycle.ts`) owns the full record; this is the slice the
 * duplicate block needs.
 */
export interface InFlightCommand {
  action: string;
  /** The object acted on (a control name, a device kind). Absent means "the action as a whole". */
  target?: string | null;
}

export interface CapabilityPreferences {
  /**
   * The remote-control interlock (plan 6.6). False makes the session view
   * only: hardware commands are disabled, Abort and Stop are not.
   */
  controlEnabled: boolean;
}

export const DEFAULT_CAPABILITY_PREFERENCES: Readonly<CapabilityPreferences> = { controlEnabled: true };

export interface CapabilityInputs {
  /** The status `freshEquipmentStatus` returned: `undefined` whenever it is not fresh. */
  status: EquipmentState | undefined;
  /**
   * The status is not fresh, but the link answered earlier and has not
   * failed since: Stale, not lost (mapDaemonLink's rule). Only the disabled
   * reason changes; nothing is allowed on stale status.
   */
  linkStale?: boolean;
  /** The latest `GET /camera` descriptor, whichever connection it described. */
  camera?: CameraDescriptor | null;
  drivers?: DriverCapabilityReport | null;
  /** Null when no transport is configured. */
  transport: CommandTransport | null;
  /**
   * The daemon's own HTTP API is reachable from this page (direct, loopback,
   * Tauri or the HTTPS proxy; plan 6.9). Autofocus is never relayed, so its
   * abort depends on this. Defaults to `transport === "direct"`.
   */
  daemonHttpReachable?: boolean;
  /** The daemon's published registry (`GET /commands`). Absent when not loaded: nothing is gated on it. */
  commands?: ReadonlyMap<string, CommandSpec> | readonly CommandSpec[] | null;
  inFlight?: readonly InFlightCommand[];
  preferences?: Partial<CapabilityPreferences>;
  /**
   * The camera connection a `409 camera_reconnect_required` was last received
   * for. It keeps live view and capture disabled until a new `connection_id`
   * appears, even if the activity has not reached `/status` yet.
   */
  reconnectRequiredFor?: string | null;
}

export type CameraActivity = CameraDescriptor["activity"];

/** The camera as the fresh status reports it. */
export interface CameraFacts {
  connected: boolean;
  connectionId: string | null;
  activity: CameraActivity | null;
  /** The daemon's `streaming` flag: "Live view on". */
  streaming: boolean;
  exposing: boolean;
  lastError: string | null;
  /** Activity `error` with a live `connection_id`, or a 409 for this connection (plan 4.3). */
  reconnectRequired: boolean;
}

export interface CapabilityContext {
  readonly transport: CommandTransport | null;
  readonly daemonHttpReachable: boolean;
  /** Fresh status only. */
  readonly status: EquipmentState | undefined;
  /** The link is Live: a fresh status exists. */
  readonly linkLive: boolean;
  /** Not Live, but Stale rather than lost (see CapabilityInputs.linkStale). */
  readonly linkStale: boolean;
  /** Null while the status is not fresh: the camera's state is unknown. */
  readonly camera: CameraFacts | null;
  /**
   * The descriptor, unless fresh status contradicts it (no camera, or a
   * different `connection_id`). Camera UI state is keyed by connection.
   */
  readonly descriptor: CameraDescriptor | null;
  readonly drivers: DriverCapabilityReport | null;
  readonly commands: ReadonlyMap<string, CommandSpec> | null;
  readonly inFlight: readonly InFlightCommand[];
  readonly preferences: Readonly<CapabilityPreferences>;
}

/** Disabled-control reasons, in the plan's words (4.3, 4.4, 6.1.4-6.1.12, 6.2.4). */
export const REASONS = {
  noTransport: "No hardware transport configured",
  noLink: "No daemon link",
  /** The link answered earlier and has not failed, but its status is no longer fresh (S6). */
  statusStale: "Status stale",
  viewOnly: "View only: turn on “Enable control for this session” to send commands",
  relayRefused: "Not available over the relay: needs a direct connection",
  notPublished: (action: string) => `This daemon build does not publish ${action}`,
  duplicate: "Already requested; waiting for the result",
  noCamera: "No camera connected",
  cameraAlreadyConnected: "A camera is already connected. Disconnect it first.",
  cameraConnecting: "Camera is connecting",
  cameraDisconnecting: "Camera is disconnecting",
  cameraError: (lastError: string | null) => (lastError ? `Camera error: ${lastError}` : "Camera error"),
  reconnectRequired: "Stream state uncertain: reconnect required",
  exposing: "Camera busy: exposure in progress",
  downloading: "Camera busy: downloading a frame",
  processing: "Camera busy: processing a frame",
  autofocus: "Camera busy: autofocus in progress",
  descriptorMissing: "Camera details not loaded yet",
  unsupported: "Not supported by this camera driver",
  noFormat: "Select a live-view format",
  stillOnly: "This format fires the shutter for every frame. Choose a live-view format.",
  notPreviewable: "Not previewable",
  liveViewOn: "Live view is already on",
  liveViewOff: "Live view is off",
  stopDuringExposure: "Cannot stop during an exposure (exposure_abort_unsupported)",
  noCaptureFormat: "Select an available sensor stream format before capturing.",
  formatNotCapturable: "This format cannot be saved as a capture",
  cameraCommandInFlight: "A camera command is still in progress",
  chooseDriver: "Choose a camera driver",
  driversMissing: "Driver list not loaded yet",
  driverMissing: (driver: string) => `${driver}: not in this daemon build`,
  driverUnavailable: (label: string, reason: string | undefined, compiled: boolean) =>
    `${label}: ${reason ?? (compiled ? "disabled in configuration" : "not compiled in this build")}`,
  // Kept verbatim from HardwareConsole (plan 6.2.4).
  scanWhileActive: "Stop preview or capture before refreshing device discovery.",
  scanWhileConnected: "The active camera is shown from live status. Disconnect it before rescanning the camera bus.",
  controlReadOnly: "Read-only on this camera",
  mountDisconnected: "Mount not connected",
  focuserDisconnected: "Focuser not connected",
  noMotionDevices: "No motion devices connected",
  noDaemonHttp: "Daemon not reachable over HTTP from this page (autofocus is not relayed)",
} as const;

/**
 * The command transport this runtime uses. `getHardwareTransport()` picks
 * Django or the daemon; `usesDjangoRelay()` also honours the browser's
 * direct-daemon escape hatch, so it is the one that decides.
 */
export function currentCommandTransport(): CommandTransport {
  return usesDjangoRelay() ? "relay" : "direct";
}

function nonEmpty(value: string | null | undefined): string | null {
  return typeof value === "string" && value.length > 0 ? value : null;
}

/** Null when status says there is no camera on this connection. */
function matchingDescriptor(status: EquipmentState | undefined, descriptor: CameraDescriptor | null | undefined): CameraDescriptor | null {
  if (!descriptor?.connected) return null;
  if (!status) return descriptor;
  const camera = status.camera;
  if (camera?.connected !== true) return null;
  const live = nonEmpty(camera.connection_id);
  const described = nonEmpty(descriptor.connection_id);
  return live !== null && described !== null && live !== described ? null : descriptor;
}

function cameraFacts(
  status: EquipmentState | undefined,
  descriptor: CameraDescriptor | null,
  reconnectRequiredFor: string | null | undefined,
): CameraFacts | null {
  if (!status) return null;
  const camera = status.camera;
  if (!camera) {
    return { connected: false, connectionId: null, activity: null, streaming: false, exposing: false, lastError: null, reconnectRequired: false };
  }
  const connectionId = nonEmpty(camera.connection_id);
  // An older daemon may omit `status`; the descriptor of the same connection fills in.
  const activity = camera.status ?? descriptor?.activity ?? null;
  const lastError = camera.last_error ?? descriptor?.last_error ?? null;
  const reconnectRequired = connectionId !== null
    && (activity === "error" || nonEmpty(reconnectRequiredFor) === connectionId);
  return {
    connected: camera.connected === true,
    connectionId,
    activity,
    streaming: camera.streaming ?? activity === "streaming",
    exposing: camera.exposing === true || activity === "exposing",
    lastError,
    reconnectRequired,
  };
}

function registryMap(commands: CapabilityInputs["commands"]): ReadonlyMap<string, CommandSpec> | null {
  if (!commands) return null;
  if (commands instanceof Map) return commands;
  return new Map((commands as readonly CommandSpec[]).map((spec) => [spec.name, spec]));
}

export function buildCapabilityContext(inputs: CapabilityInputs): CapabilityContext {
  const descriptor = matchingDescriptor(inputs.status, inputs.camera);
  return {
    transport: inputs.transport,
    daemonHttpReachable: inputs.daemonHttpReachable ?? inputs.transport === "direct",
    status: inputs.status,
    linkLive: inputs.status !== undefined,
    linkStale: inputs.status === undefined && inputs.linkStale === true,
    camera: cameraFacts(inputs.status, descriptor, inputs.reconnectRequiredFor),
    descriptor,
    drivers: inputs.drivers ?? null,
    commands: registryMap(inputs.commands),
    inFlight: inputs.inFlight ?? [],
    preferences: { ...DEFAULT_CAPABILITY_PREFERENCES, ...inputs.preferences },
  };
}

// ── Shared gates ─────────────────────────────────────────────────────────

/** A record without a target blocks every target of its action: the safe reading. */
function isInFlight(ctx: CapabilityContext, action: string, target?: string): boolean {
  return ctx.inFlight.some((command) =>
    command.action === action && (target === undefined || command.target == null || command.target === target));
}

/** Commands that hold or change the camera, so "Ready to capture" waits for them. */
function isCameraCommand(command: InFlightCommand): boolean {
  return command.action.startsWith("camera.")
    || command.target === "camera"
    // Autofocus drives the camera through the same acquisition lock.
    || command.action === "focus/run"
    || command.action === "focus.run";
}

/** Why nothing can be sent while the link is not Live: "Status stale" or "No daemon link" (S2, S6). */
export function linkReason(ctx: Pick<CapabilityContext, "linkStale">): string {
  return ctx.linkStale ? REASONS.statusStale : REASONS.noLink;
}

/** Transport, link, interlock and registry: everything before the device's own state. */
export function commandGate(ctx: CapabilityContext, action: string): Capability {
  if (ctx.transport === null) return no(REASONS.noTransport);
  if (!ctx.linkLive) return no(linkReason(ctx));
  if (!ctx.preferences.controlEnabled) return no(REASONS.viewOnly);
  if (ctx.commands) {
    const spec = ctx.commands.get(action);
    if (!spec) return no(REASONS.notPublished(action));
    // Published for the direct transport only: unsafe at relay latency (D12).
    if (ctx.transport === "relay" && spec.relay_allowed === false) return no(REASONS.relayRefused);
  }
  return OK;
}

/** The camera is connected on a fresh link. Call after `commandGate`, which proves freshness. */
function connectedCamera(ctx: CapabilityContext): CameraFacts | null {
  return ctx.camera?.connected === true ? ctx.camera : null;
}

/** Why the camera cannot start another acquisition, or null when it can. */
function cameraBusyReason(ctx: CapabilityContext, camera: CameraFacts): string | null {
  switch (camera.activity) {
    case "connecting": return REASONS.cameraConnecting;
    case "disconnecting": return REASONS.cameraDisconnecting;
    case "exposing": return REASONS.exposing;
    case "downloading": return REASONS.downloading;
    case "processing": return REASONS.processing;
    default: break;
  }
  if (camera.exposing || ctx.status?.busy?.exposing === true) return REASONS.exposing;
  if (ctx.status?.busy?.autofocus === true) return REASONS.autofocus;
  return null;
}

/** Error states that block acquisition: reconnect required first, as the daemon checks it first. */
function cameraErrorReason(camera: CameraFacts): string | null {
  if (camera.reconnectRequired) return REASONS.reconnectRequired;
  if (camera.activity === "error") return REASONS.cameraError(camera.lastError);
  return null;
}

// ── Camera ───────────────────────────────────────────────────────────────

/**
 * Whether a format can be previewed on this camera. Matches today's
 * `canStartCameraPreview` (`components/captureCameraBundle.ts`): a still
 * format is refused only on bodies with dedicated stills, as the daemon
 * refuses it (`still_stream_unarchived`). New: `previewable === false` is
 * refused too; an older daemon that omits the field is not.
 */
function formatPreviewReason(descriptor: CameraDescriptor, format: CamFormat | undefined): string | null {
  if (!descriptor.capabilities.supports_stream) return REASONS.unsupported;
  if (!format) return REASONS.noFormat;
  if (descriptor.capabilities.supports_dedicated_still && format.mode !== "liveview") return REASONS.stillOnly;
  if (format.previewable === false) return REASONS.notPreviewable;
  return null;
}

export function canStartLiveView(ctx: CapabilityContext, format: CamFormat | undefined): Capability {
  const gate = commandGate(ctx, "camera.start_stream");
  if (!gate.ok) return gate;
  const camera = connectedCamera(ctx);
  if (!camera) return no(REASONS.noCamera);
  const error = cameraErrorReason(camera);
  if (error) return no(error);
  if (camera.streaming) return no(REASONS.liveViewOn);
  const busy = cameraBusyReason(ctx, camera);
  if (busy) return no(busy);
  if (!ctx.descriptor) return no(REASONS.descriptorMissing);
  const formatReason = formatPreviewReason(ctx.descriptor, format);
  if (formatReason) return no(formatReason);
  if (isInFlight(ctx, "camera.start_stream")) return no(REASONS.duplicate);
  return OK;
}

export function canStopLiveView(ctx: CapabilityContext): Capability {
  const gate = commandGate(ctx, "camera.stop_stream");
  if (!gate.ok) return gate;
  const camera = connectedCamera(ctx);
  if (!camera) return no(REASONS.noCamera);
  if (!camera.streaming) return no(REASONS.liveViewOff);
  if (camera.exposing) return no(REASONS.stopDuringExposure);
  const busy = cameraBusyReason(ctx, camera);
  if (busy) return no(busy);
  if (isInFlight(ctx, "camera.stop_stream")) return no(REASONS.duplicate);
  return OK;
}

/**
 * Capture through `captureCameraBundle`: a dedicated still needs no format;
 * otherwise the capture comes from a sensor stream, which needs a format the
 * daemon can save.
 */
export function canCapture(ctx: CapabilityContext, format: CamFormat | undefined): Capability {
  const gate = commandGate(ctx, "camera.capture");
  if (!gate.ok) return gate;
  const camera = connectedCamera(ctx);
  if (!camera) return no(REASONS.noCamera);
  const error = cameraErrorReason(camera);
  if (error) return no(error);
  const busy = cameraBusyReason(ctx, camera);
  if (busy) return no(busy);
  const capability = captureCapability(ctx.descriptor, format);
  if (!capability.ok) return capability;
  if (isInFlight(ctx, "camera.capture")) return no(REASONS.duplicate);
  return OK;
}

function captureCapability(descriptor: CameraDescriptor | null, format: CamFormat | undefined): Capability {
  if (!descriptor) return no(REASONS.descriptorMissing);
  if (descriptor.capabilities.supports_dedicated_still) return OK;
  if (!descriptor.capabilities.supports_stream) return no(REASONS.unsupported);
  if (!format) return no(REASONS.noCaptureFormat);
  if (format.capture_supported === false) return no(REASONS.formatNotCapturable);
  return OK;
}

/**
 * The derived "Ready to capture" phrase (plan 4.1). All four must hold: link
 * Live; camera Connected and Idle or in Live view; no camera command in
 * flight; capture capability present. It describes the rig, so the
 * interlock and the registry do not enter into it; `canCapture` gates the button.
 */
export function readyToCapture(ctx: CapabilityContext): Capability {
  if (!ctx.linkLive) return no(linkReason(ctx));
  const camera = connectedCamera(ctx);
  if (!camera) return no(REASONS.noCamera);
  const error = cameraErrorReason(camera);
  if (error) return no(error);
  const busy = cameraBusyReason(ctx, camera);
  if (busy) return no(busy);
  if (camera.activity === "disconnected") return no(REASONS.noCamera);
  if (ctx.inFlight.some(isCameraCommand)) return no(REASONS.cameraCommandInFlight);
  if (!ctx.descriptor) return no(REASONS.descriptorMissing);
  const caps = ctx.descriptor.capabilities;
  if (!caps.supports_dedicated_still && !caps.supports_stream) return no(REASONS.unsupported);
  return OK;
}

export function canConnectCamera(ctx: CapabilityContext, driverId: string | null | undefined): Capability {
  const gate = commandGate(ctx, "equipment.connect");
  if (!gate.ok) return gate;
  const camera = ctx.camera;
  if (camera?.activity === "connecting") return no(REASONS.cameraConnecting);
  if (camera?.connected === true) return no(REASONS.cameraAlreadyConnected);
  if (!driverId) return no(REASONS.chooseDriver);
  if (!ctx.drivers) return no(REASONS.driversMissing);
  const driver = ctx.drivers.camera.find((entry) => entry.id === driverId);
  if (!driver) return no(REASONS.driverMissing(driverId));
  if (!driver.enabled) return no(REASONS.driverUnavailable(driver.label, driver.reason, driver.compiled));
  if (isInFlight(ctx, "equipment.connect", "camera")) return no(REASONS.duplicate);
  return OK;
}

/**
 * The camera bus scan, with HardwareConsole's gating and copy: never while a
 * camera is streaming, exposing or connected. The relay forwards
 * `equipment.discover` to the daemon (`discoverDevices`), as HardwareConsole
 * uses it today, so both transports may scan; `CameraControls` hides its own
 * scan button on the relay, a narrower rule its comment no longer justifies.
 */
export function canScanDevices(ctx: CapabilityContext): Capability {
  const gate = commandGate(ctx, "equipment.discover");
  if (!gate.ok) return gate;
  const camera = ctx.camera;
  if (camera?.streaming || camera?.exposing) return no(REASONS.scanWhileActive);
  if (camera?.connected === true) return no(REASONS.scanWhileConnected);
  if (isInFlight(ctx, "equipment.discover")) return no(REASONS.duplicate);
  return OK;
}

/**
 * One generated camera control (plan 6.1.4). Never during an exposure: the
 * daemon would answer `409 camera_busy`.
 */
/** The lifecycle target of a write to `name`, as the action registry builds it. */
function parameterTarget(name: string): string {
  return actionRegistry.hardware("camera.set_parameter")?.target({ name }) ?? `camera:${name}`;
}

export function canSetParameter(ctx: CapabilityContext, name: string): Capability {
  const gate = commandGate(ctx, "camera.set_parameter");
  if (!gate.ok) return gate;
  const camera = connectedCamera(ctx);
  if (!camera) return no(REASONS.noCamera);
  const busy = cameraBusyReason(ctx, camera);
  if (busy) return no(busy);
  if (!ctx.descriptor) return no(REASONS.descriptorMissing);
  const control = ctx.descriptor.controls.find((entry) => entry.name === name);
  if (!control) return no(REASONS.unsupported);
  if (control.read_only) return no(REASONS.controlReadOnly);
  // Records carry the registry's target ("camera:iso"), not the bare name.
  if (isInFlight(ctx, "camera.set_parameter", parameterTarget(name))) return no(REASONS.duplicate);
  return OK;
}

// ── Abort class (plan 4.5 rule 3) ────────────────────────────────────────

/**
 * `mount.abort`, `focuser.abort`, `focus/abort`, and the header's Stop motion
 * (which sends the mount and focuser aborts, and the autofocus abort when the
 * daemon is reachable over HTTP; plan 5.4).
 */
export type AbortTarget = "mount" | "focuser" | "autofocus" | "motion";

/**
 * Never gated on busy state, freshness, the interlock or other in-flight
 * commands. Disabled only without a transport, or when fresh status shows the
 * device disconnected. Unknown or stale status keeps it enabled: sending an
 * abort over a slow but working link is harmless and may matter.
 */
export function canAbort(ctx: CapabilityContext, target: AbortTarget): Capability {
  if (target === "autofocus") {
    // `focus/abort` always goes to the daemon's own HTTP API.
    if (!ctx.daemonHttpReachable) return no(REASONS.noDaemonHttp);
  } else if (ctx.transport === null) {
    return no(REASONS.noTransport);
  }
  const status = ctx.status;
  if (!status) return OK;
  const mount = status.mount?.connected === true;
  const focuser = status.focuser?.connected === true;
  switch (target) {
    case "mount": return mount ? OK : no(REASONS.mountDisconnected);
    // Autofocus abort is enabled while the focuser is connected (plan 6.1.9).
    case "focuser":
    case "autofocus": return focuser ? OK : no(REASONS.focuserDisconnected);
    case "motion": return mount || focuser ? OK : no(REASONS.noMotionDevices);
  }
}

/**
 * Abort exposure (plan 0 row 8, 6.1.5): visible, and disabled with the
 * limitation and the remaining estimate until a driver reports
 * `supports_exposure_abort`. Once supported it is abort-class.
 */
export function canAbortExposure(ctx: CapabilityContext, remainingMs?: number | null): Capability {
  if (ctx.transport === null) return no(REASONS.noTransport);
  if (ctx.status && ctx.camera?.connected !== true) return no(REASONS.noCamera);
  if (!ctx.descriptor) return no(REASONS.descriptorMissing);
  const camera = ctx.status?.camera;
  const supported = ctx.descriptor.capabilities.supports_exposure_abort &&
    (ctx.commands?.has("camera.abort_exposure") ?? camera?.capture_actions?.includes("camera.abort_exposure"));
  if (!supported || !camera?.exposure_abortable) {
    const reason = supported && camera?.exposing
      ? "No open bulb shutter. Timed exposures cannot be cut short" : REASONS.unsupported;
    const ends = typeof remainingMs === "number" && Number.isFinite(remainingMs) && remainingMs > 0
      ? `. The exposure ends in about ${formatDuration(remainingMs)}.`
      : "";
    return no(`${reason}${ends}`);
  }
  return OK;
}
