import { describe, expect, it } from "vitest";
import type { CameraDescriptor, CamFormat, CommandSpec, DriverCapabilityReport } from "../api/achernar";
import { canStartCameraPreview } from "../features/observe/capture/captureCameraBundle";
import type { EquipmentState } from "../types/achernar";
import {
  buildCapabilityContext,
  canAbort,
  canAbortExposure,
  canCapture,
  canConnectCamera,
  canScanDevices,
  canSetParameter,
  canStartLiveView,
  canStopLiveView,
  type Capability,
  type CapabilityContext,
  type CapabilityInputs,
  readyToCapture,
  REASONS,
} from "./capabilities";
import { formatDuration } from "./format/time";

// ── Fixtures ─────────────────────────────────────────────────────────────

type CameraStatus = NonNullable<EquipmentState["camera"]>;

const LIVEVIEW: CamFormat = { index: 0, format: "Mjpeg", width: 960, height: 640, bin: 1, framerate: 30, mode: "liveview", previewable: true, capture_supported: true };
const STILL: CamFormat = { index: 1, format: "Raw16", width: 6000, height: 4000, bin: 1, framerate: -1, mode: "still", previewable: false, capture_supported: true };
const MONO16: CamFormat = { index: 2, format: "Mono16", width: 1280, height: 960, bin: 2, framerate: -1, mode: "liveview", previewable: false, capture_supported: true };
const YUV: CamFormat = { index: 3, format: "Yuv2", width: 640, height: 480, bin: 1, framerate: 30, mode: "liveview", previewable: false, capture_supported: false };
const LEGACY: CamFormat = { index: 4, format: "Mono8", width: 640, height: 480, bin: 1, framerate: 30, mode: "liveview" };

function cameraStatus(overrides: Partial<CameraStatus> = {}): CameraStatus {
  return { name: "Canon EOS R50", connected: true, connection_id: "conn-1", cooling: false, temperature: null, status: "idle", streaming: false, exposing: false, last_error: null, ...overrides };
}

function status(camera: Partial<CameraStatus> | null = {}, rest: Partial<EquipmentState> = {}): EquipmentState {
  return { connected: true, camera: camera === null ? null : cameraStatus(camera), ...rest };
}

function descriptor(overrides: Partial<CameraDescriptor> = {}, caps: Partial<CameraDescriptor["capabilities"]> = {}): CameraDescriptor {
  return {
    connected: true,
    connection_id: "conn-1",
    name: "Canon EOS R50",
    driver_id: "gphoto2",
    device_index: 0,
    hardware_id: null,
    activity: "idle",
    streaming: false,
    active_format_index: null,
    operation_id: null,
    exposure_progress: null,
    temperature_c: null,
    cooler_on: null,
    last_error: null,
    capabilities: {
      supports_stream: true,
      supports_dedicated_still: true,
      supports_exposure_abort: false,
      supports_cooling: false,
      supports_temperature: false,
      supports_hardware_binning: false,
      supports_roi: false,
      ...caps,
    },
    formats: [LIVEVIEW, STILL],
    controls: [
      { name: "iso", kind: "selection", read_only: false, min: 0, max: 20, step: 1, default: 0, current: 3, choices: ["100", "200", "400", "800"] },
      { name: "battery", kind: "percent", read_only: true, min: 0, max: 100, step: 1, default: 0, current: 80, choices: [] },
    ],
    latest_frame: null,
    ...overrides,
  };
}

const DRIVERS: DriverCapabilityReport = {
  bridge_version: "test",
  camera: [
    { id: "gphoto2", label: "gphoto2", compiled: true, enabled: true },
    { id: "svb", label: "SVBONY", compiled: false, enabled: false },
    { id: "zwo", label: "ZWO ASI", compiled: true, enabled: false, reason: "disabled: no SDK found" },
  ],
  mount: [],
  focuser: [],
};

function ctx(inputs: Partial<CapabilityInputs> = {}): CapabilityContext {
  return buildCapabilityContext({ status: status(), camera: descriptor(), drivers: DRIVERS, transport: "direct", ...inputs });
}

const ok: Capability = { ok: true };
const no = (reason: string): Capability => ({ ok: false, reason });

// ── Context ──────────────────────────────────────────────────────────────

describe("buildCapabilityContext", () => {
  it("fills defaults: control enabled, no commands in flight, daemon HTTP reachable only when direct", () => {
    const direct = buildCapabilityContext({ status: undefined, transport: "direct" });
    expect(direct.preferences.controlEnabled).toBe(true);
    expect(direct.inFlight).toEqual([]);
    expect(direct.daemonHttpReachable).toBe(true);
    expect(direct.linkLive).toBe(false);
    expect(direct.camera).toBeNull();
    expect(buildCapabilityContext({ status: undefined, transport: "relay" }).daemonHttpReachable).toBe(false);
    expect(buildCapabilityContext({ status: undefined, transport: "relay", daemonHttpReachable: true }).daemonHttpReachable).toBe(true);
  });

  it("indexes a registry given as an array", () => {
    const specs: CommandSpec[] = [{ name: "camera.capture", method: "POST", path: "camera/capture", description: "" }];
    expect(ctx({ commands: specs }).commands?.get("camera.capture")?.path).toBe("camera/capture");
  });

  it.each([
    ["the same connection", status(), descriptor(), true],
    ["a descriptor from an older connection", status({ connection_id: "conn-2" }), descriptor(), false],
    ["fresh status with no camera", status(null), descriptor(), false],
    ["a descriptor of no connection", status(), descriptor({ connected: false }), false],
    ["an older daemon without connection ids", status({ connection_id: null }), descriptor({ connection_id: null }), true],
    ["stale status (nothing contradicts it)", undefined, descriptor(), true],
  ])("keeps the descriptor only when status does not contradict it: %s", (_name, s, d, kept) => {
    expect(ctx({ status: s, camera: d }).descriptor !== null).toBe(kept);
  });

  it.each([
    ["error with a live connection id", { status: "error", connection_id: "conn-1" } as const, undefined, true],
    ["error without a connection id", { status: "error", connection_id: null } as const, undefined, false],
    ["idle, but a 409 arrived for this connection", {}, "conn-1", true],
    ["idle, and the 409 was for the previous connection", { connection_id: "conn-2" }, "conn-1", false],
  ])("derives reconnect required: %s", (_name, camera, rejectedFor, expected) => {
    expect(ctx({ status: status(camera), reconnectRequiredFor: rejectedFor }).camera?.reconnectRequired).toBe(expected);
  });
});

// ── Shared command gates ─────────────────────────────────────────────────

const registry = (relayAllowed: Record<string, boolean | undefined>): CommandSpec[] =>
  Object.entries(relayAllowed).map(([name, relay_allowed]) => ({ name, method: "POST", path: name, description: "", relay_allowed }));

const COMMANDS: Array<[string, string, (c: CapabilityContext) => Capability]> = [
  ["canStartLiveView", "camera.start_stream", (c) => canStartLiveView(c, LIVEVIEW)],
  ["canStopLiveView", "camera.stop_stream", (c) => canStopLiveView(c)],
  ["canCapture", "camera.capture", (c) => canCapture(c, LIVEVIEW)],
  ["canSetParameter", "camera.set_parameter", (c) => canSetParameter(c, "iso")],
];

describe.each(COMMANDS)("%s shared gates (plan 4.5, 6.1.12, 6.6)", (_name, action, predicate) => {
  // Each command needs a state in which it would otherwise be allowed.
  const base = action === "camera.stop_stream" ? status({ status: "streaming", streaming: true }) : status();

  it.each([
    ["no transport configured", { transport: null }, no(REASONS.noTransport)],
    ["no fresh status", { status: undefined }, no(REASONS.noLink)],
    ["stale status (answered earlier, no failure since)", { status: undefined, linkStale: true }, no(REASONS.statusStale)],
    ["view only (interlock off)", { preferences: { controlEnabled: false } }, no(REASONS.viewOnly)],
    ["the daemon does not publish the action", { commands: registry({ "other.action": true }) }, no(REASONS.notPublished(action))],
    ["relay refuses a direct-only action", { transport: "relay", commands: registry({ [action]: false }) }, no(REASONS.relayRefused)],
    ["direct ignores relay_allowed", { transport: "direct", commands: registry({ [action]: false }) }, ok],
    ["the relay carries an allowed action", { transport: "relay", commands: registry({ [action]: true }) }, ok],
    ["a registry that is not loaded gates nothing", { commands: null }, ok],
  ] satisfies Array<[string, Partial<CapabilityInputs>, Capability]>)("%s", (_case, inputs, expected) => {
    expect(predicate(ctx({ status: base, ...inputs }))).toEqual(expected);
  });

  it("blocks a duplicate of the same action", () => {
    // The registry's target shape: "camera" for stream and capture, "camera:iso" for a control write.
    const target = action === "camera.set_parameter" ? "camera:iso" : "camera";
    expect(predicate(ctx({ status: base, inFlight: [{ action, target }] }))).toEqual(no(REASONS.duplicate));
  });

  it("does not block on an unrelated command in flight", () => {
    expect(predicate(ctx({ status: base, inFlight: [{ action: "focuser.move_relative" }] }))).toEqual(ok);
  });
});

// ── Live view ────────────────────────────────────────────────────────────

describe("canStartLiveView (plan 6.1.4, 6.1.12)", () => {
  it.each([
    ["an idle camera and a live-view format", {}, {}, LIVEVIEW, ok],
    ["no camera in fresh status", { status: status(null) }, {}, LIVEVIEW, no(REASONS.noCamera)],
    ["a disconnected camera", { status: status({ connected: false, status: "disconnected" }) }, {}, LIVEVIEW, no(REASONS.noCamera)],
    ["reconnect required", { status: status({ status: "error", last_error: "PTP timeout" }) }, {}, LIVEVIEW, no(REASONS.reconnectRequired)],
    ["a 409 camera_reconnect_required on this connection", { reconnectRequiredFor: "conn-1" }, {}, LIVEVIEW, no(REASONS.reconnectRequired)],
    ["error with no connection", { status: status({ status: "error", connection_id: null, last_error: "USB gone" }) }, {}, LIVEVIEW, no("Camera error: USB gone")],
    ["live view already on", { status: status({ status: "streaming", streaming: true }) }, {}, LIVEVIEW, no(REASONS.liveViewOn)],
    ["exposing", { status: status({ status: "exposing", exposing: true }) }, {}, LIVEVIEW, no(REASONS.exposing)],
    ["processing a frame", { status: status({ status: "processing" }) }, {}, LIVEVIEW, no(REASONS.processing)],
    ["connecting", { status: status({ status: "connecting" }) }, {}, LIVEVIEW, no(REASONS.cameraConnecting)],
    ["an autofocus sweep holds the camera", { status: status({}, { busy: { autofocus: true } as EquipmentState["busy"] }) }, {}, LIVEVIEW, no(REASONS.autofocus)],
    ["no descriptor yet", { camera: null }, {}, LIVEVIEW, no(REASONS.descriptorMissing)],
    ["no streaming support", {}, { supports_stream: false }, LIVEVIEW, no(REASONS.unsupported)],
    ["no format selected", {}, {}, undefined, no(REASONS.noFormat)],
    ["a still format on a dedicated-still body", {}, {}, STILL, no(REASONS.stillOnly)],
    ["a still format without dedicated stills (as today)", {}, { supports_dedicated_still: false }, { ...STILL, previewable: true }, ok],
    ["a format the preview cannot show", {}, {}, MONO16, no(REASONS.notPreviewable)],
    ["an older daemon that omits previewable", {}, {}, LEGACY, ok],
  ] satisfies Array<[string, Partial<CapabilityInputs>, Partial<CameraDescriptor["capabilities"]>, CamFormat | undefined, Capability]>)(
    "%s",
    (_name, inputs, caps, format, expected) => {
      expect(canStartLiveView(ctx({ camera: descriptor({}, caps), ...inputs }), format)).toEqual(expected);
    },
  );

  it("is enabled again once a new connection id replaces the errored one", () => {
    const after = ctx({ status: status({ connection_id: "conn-2" }), camera: descriptor({ connection_id: "conn-2" }), reconnectRequiredFor: "conn-1" });
    expect(canStartLiveView(after, LIVEVIEW)).toEqual(ok);
  });

  // Today's rule lives in captureCameraBundle.canStartCameraPreview. With the
  // link and camera state allowing it, and `previewable` absent (as from an
  // older daemon), the new predicate must agree with it in every case.
  const parity = [true, false].flatMap((dedicated) => [true, false].flatMap((stream) =>
    [undefined, LEGACY, { ...LEGACY, mode: "still" as const }].map((format) => [dedicated, stream, format] as const)));

  it.each(parity)("matches canStartCameraPreview: dedicated %s, stream %s, format %o", (dedicated, stream, format) => {
    const d = descriptor({}, { supports_dedicated_still: dedicated, supports_stream: stream });
    expect(canStartLiveView(ctx({ camera: d }), format).ok).toBe(canStartCameraPreview(d, format));
  });

  it("matches canStartCameraPreview when there is no descriptor", () => {
    expect(canStartLiveView(ctx({ camera: null }), LIVEVIEW).ok).toBe(canStartCameraPreview(null, LIVEVIEW));
  });
});

describe("canStopLiveView (plan 6.1.5, 6.1.12)", () => {
  const streaming = { status: "streaming", streaming: true } as const;

  it.each([
    ["live view on", status(streaming), {}, ok],
    ["live view off", status(), {}, no(REASONS.liveViewOff)],
    ["no camera", status(null), {}, no(REASONS.noCamera)],
    ["a capture exposing from the stream", status({ ...streaming, status: "exposing", exposing: true }), {}, no(REASONS.stopDuringExposure)],
    ["exposing on a driver that can abort", status({ ...streaming, status: "exposing", exposing: true }), { supports_exposure_abort: true }, no(REASONS.stopDuringExposure)],
    ["processing the captured frame", status({ ...streaming, status: "processing" }), {}, no(REASONS.processing)],
    ["reconnect required (stopping stays allowed)", status({ ...streaming, status: "error" }), {}, ok],
  ] satisfies Array<[string, EquipmentState, Partial<CameraDescriptor["capabilities"]>, Capability]>)("%s", (_name, s, caps, expected) => {
    expect(canStopLiveView(ctx({ status: s, camera: descriptor({}, caps) }))).toEqual(expected);
  });
});

// ── Capture ──────────────────────────────────────────────────────────────

describe("canCapture (plan 6.1.5, 6.1.12, S16)", () => {
  const sensor = { supports_dedicated_still: false } as const;

  it.each([
    ["a dedicated still needs no format", {}, {}, undefined, ok],
    ["a dedicated still ignores the stream format", {}, {}, YUV, ok],
    ["from a sensor stream with a savable format", {}, sensor, MONO16, ok],
    ["while live view is on", { status: status({ status: "streaming", streaming: true }) }, {}, undefined, ok],
    ["reconnect required (activity error, live connection id)", { status: status({ status: "error", last_error: "I/O error" }) }, {}, undefined, no(REASONS.reconnectRequired)],
    ["reconnect required (409 on this connection)", { reconnectRequiredFor: "conn-1" }, {}, undefined, no(REASONS.reconnectRequired)],
    ["camera error without a connection", { status: status({ status: "error", connection_id: null }) }, {}, undefined, no(REASONS.cameraError(null))],
    ["an exposure in progress", { status: status({ status: "exposing", exposing: true }) }, {}, undefined, no(REASONS.exposing)],
    ["downloading", { status: status({ status: "downloading" }) }, {}, undefined, no(REASONS.downloading)],
    ["disconnecting", { status: status({ status: "disconnecting" }) }, {}, undefined, no(REASONS.cameraDisconnecting)],
    ["no camera", { status: status(null) }, {}, undefined, no(REASONS.noCamera)],
    ["no descriptor yet", { camera: null }, {}, undefined, no(REASONS.descriptorMissing)],
    ["no still and no stream", {}, { supports_dedicated_still: false, supports_stream: false }, MONO16, no(REASONS.unsupported)],
    ["a sensor stream with no format selected", {}, sensor, undefined, no(REASONS.noCaptureFormat)],
    ["a sensor stream in a format the daemon cannot save", {}, sensor, YUV, no(REASONS.formatNotCapturable)],
    ["a sensor stream from an older daemon", {}, sensor, LEGACY, ok],
  ] satisfies Array<[string, Partial<CapabilityInputs>, Partial<CameraDescriptor["capabilities"]>, CamFormat | undefined, Capability]>)(
    "%s",
    (_name, inputs, caps, format, expected) => {
      expect(canCapture(ctx({ camera: descriptor({}, caps), ...inputs }), format)).toEqual(expected);
    },
  );
});

describe("readyToCapture (plan 4.1: all four conditions)", () => {
  it.each([
    ["link Live, camera idle, nothing in flight, stills supported", {}, ok],
    ["camera in live view", { status: status({ status: "streaming", streaming: true }) }, ok],
    ["link not Live", { status: undefined }, no(REASONS.noLink)],
    ["no camera", { status: status(null) }, no(REASONS.noCamera)],
    ["camera exposing", { status: status({ status: "exposing", exposing: true }) }, no(REASONS.exposing)],
    ["camera connecting", { status: status({ status: "connecting", connected: true }) }, no(REASONS.cameraConnecting)],
    ["camera reported disconnected activity", { status: status({ status: "disconnected" }) }, no(REASONS.noCamera)],
    ["reconnect required", { status: status({ status: "error" }) }, no(REASONS.reconnectRequired)],
    ["a camera command in flight", { inFlight: [{ action: "camera.set_parameter", target: "camera:iso" }] }, no(REASONS.cameraCommandInFlight)],
    ["an autofocus run in flight", { inFlight: [{ action: "focus/run" }] }, no(REASONS.cameraCommandInFlight)],
    ["a camera connect in flight", { inFlight: [{ action: "equipment.connect", target: "camera" }] }, no(REASONS.cameraCommandInFlight)],
    ["a focuser move in flight does not count", { inFlight: [{ action: "focuser.move_relative", target: "focuser" }] }, ok],
    ["capture capability absent", { camera: descriptor({}, { supports_dedicated_still: false, supports_stream: false }) }, no(REASONS.unsupported)],
    ["capability unknown (no descriptor)", { camera: null }, no(REASONS.descriptorMissing)],
    ["view only still describes the rig", { preferences: { controlEnabled: false } }, ok],
  ] satisfies Array<[string, Partial<CapabilityInputs>, Capability]>)("%s", (_name, inputs, expected) => {
    expect(readyToCapture(ctx(inputs))).toEqual(expected);
  });
});

// ── Connect and scan ─────────────────────────────────────────────────────

describe("canConnectCamera", () => {
  const empty = status({ connected: false, status: "disconnected", connection_id: null });

  it.each([
    ["an enabled driver", {}, "gphoto2", ok],
    ["no driver chosen", {}, null, no(REASONS.chooseDriver)],
    ["the driver list is not loaded", { drivers: null }, "gphoto2", no(REASONS.driversMissing)],
    ["a driver this build does not know", {}, "qhy", no(REASONS.driverMissing("qhy"))],
    ["a driver not compiled in", {}, "svb", no("SVBONY: not compiled in this build")],
    ["a driver disabled with a reason", {}, "zwo", no("ZWO ASI: disabled: no SDK found")],
    ["a camera already connected", { status: status() }, "gphoto2", no(REASONS.cameraAlreadyConnected)],
    ["a camera connecting", { status: status({ status: "connecting", connected: false }) }, "gphoto2", no(REASONS.cameraConnecting)],
    ["no daemon link", { status: undefined }, "gphoto2", no(REASONS.noLink)],
    ["a connect already in flight", { inFlight: [{ action: "equipment.connect", target: "camera" }] }, "gphoto2", no(REASONS.duplicate)],
    ["a mount connect in flight does not block", { inFlight: [{ action: "equipment.connect", target: "mount" }] }, "gphoto2", ok],
  ] satisfies Array<[string, Partial<CapabilityInputs>, string | null, Capability]>)("%s", (_name, inputs, driver, expected) => {
    expect(canConnectCamera(ctx({ status: empty, camera: null, ...inputs }), driver)).toEqual(expected);
  });
});

describe("canScanDevices (either transport; HardwareConsole gating)", () => {
  const empty = status(null);

  it.each([
    ["direct, no camera", {}, ok],
    ["via the relay, which forwards equipment.discover", { transport: "relay" }, ok],
    ["no transport", { transport: null }, no(REASONS.noTransport)],
    ["no daemon link", { status: undefined }, no(REASONS.noLink)],
    ["live view on", { status: status({ status: "streaming", streaming: true }) }, no(REASONS.scanWhileActive)],
    ["an exposure in progress", { status: status({ status: "exposing", exposing: true }) }, no(REASONS.scanWhileActive)],
    ["a camera connected", { status: status() }, no(REASONS.scanWhileConnected)],
    ["a scan in flight", { inFlight: [{ action: "equipment.discover" }] }, no(REASONS.duplicate)],
  ] satisfies Array<[string, Partial<CapabilityInputs>, Capability]>)("%s", (_name, inputs, expected) => {
    expect(canScanDevices(ctx({ status: empty, ...inputs }))).toEqual(expected);
  });
});

// ── Controls ─────────────────────────────────────────────────────────────

describe("canSetParameter", () => {
  it.each([
    ["a writable control", {}, "iso", ok],
    ["while live view is on", { status: status({ status: "streaming", streaming: true }) }, "iso", ok],
    ["a read-only control", {}, "battery", no(REASONS.controlReadOnly)],
    ["a control the camera does not report", {}, "cooler_power", no(REASONS.unsupported)],
    ["during an exposure (409 camera_busy)", { status: status({ status: "exposing", exposing: true }) }, "iso", no(REASONS.exposing)],
    ["no descriptor yet", { camera: null }, "iso", no(REASONS.descriptorMissing)],
    ["no camera", { status: status(null) }, "iso", no(REASONS.noCamera)],
    ["the same control in flight", { inFlight: [{ action: "camera.set_parameter", target: "camera:iso" }] }, "iso", no(REASONS.duplicate)],
    ["another control in flight", { inFlight: [{ action: "camera.set_parameter", target: "camera:shutter" }] }, "iso", ok],
  ] satisfies Array<[string, Partial<CapabilityInputs>, string, Capability]>)("%s", (_name, inputs, name, expected) => {
    expect(canSetParameter(ctx(inputs), name)).toEqual(expected);
  });
});

// ── Abort class (plan 4.5 rule 3) ────────────────────────────────────────

describe("canAbort (never gated on busy, freshness or in-flight commands)", () => {
  const both = status(null, { mount: { connected: true, tracking: true, ra: 1, dec: 2 }, focuser: { connected: true, moving: true, position: 100 } });
  const none = status(null, { mount: { connected: false, tracking: null, ra: null, dec: null }, focuser: null });
  const focuserOnly = status(null, { focuser: { connected: true, moving: false, position: 5 } });
  const busyEverything = status({ status: "exposing", exposing: true }, {
    mount: both.mount, focuser: both.focuser, busy: { slewing: true, autofocus: true, exposing: true } as EquipmentState["busy"],
  });

  it.each([
    ["mount", "fresh, connected", { status: both }, ok],
    ["focuser", "fresh, connected", { status: both }, ok],
    ["motion", "fresh, both connected", { status: both }, ok],
    ["autofocus", "fresh, focuser connected", { status: both }, ok],
    ["mount", "stale or unknown status", { status: undefined }, ok],
    ["focuser", "stale or unknown status", { status: undefined }, ok],
    ["motion", "stale or unknown status", { status: undefined }, ok],
    ["autofocus", "stale or unknown status", { status: undefined }, ok],
    ["mount", "busy with everything", { status: busyEverything }, ok],
    ["focuser", "other commands in flight", { status: both, inFlight: [{ action: "focuser.abort" }, { action: "focuser.move_relative" }] }, ok],
    ["motion", "view only", { status: both, preferences: { controlEnabled: false } }, ok],
    ["mount", "the relay refuses nothing here", { status: both, transport: "relay", commands: registry({}) }, ok],
    ["mount", "no transport", { status: both, transport: null }, no(REASONS.noTransport)],
    ["motion", "no transport", { status: undefined, transport: null }, no(REASONS.noTransport)],
    ["mount", "fresh, mount disconnected", { status: none }, no(REASONS.mountDisconnected)],
    ["focuser", "fresh, no focuser", { status: none }, no(REASONS.focuserDisconnected)],
    ["motion", "fresh, no motion devices", { status: none }, no(REASONS.noMotionDevices)],
    ["motion", "fresh, focuser only", { status: focuserOnly }, ok],
    ["autofocus", "fresh, focuser disconnected", { status: none }, no(REASONS.focuserDisconnected)],
    ["autofocus", "relay with no daemon HTTP", { status: both, transport: "relay" }, no(REASONS.noDaemonHttp)],
    ["autofocus", "relay on loopback (daemon HTTP reachable)", { status: both, transport: "relay", daemonHttpReachable: true }, ok],
    ["autofocus", "no command transport but daemon HTTP reachable", { status: both, transport: null, daemonHttpReachable: true }, ok],
  ] satisfies Array<[Parameters<typeof canAbort>[1], string, Partial<CapabilityInputs>, Capability]>)("%s abort: %s", (target, _name, inputs, expected) => {
    expect(canAbort(ctx(inputs), target)).toEqual(expected);
  });
});

describe("canAbortExposure (plan 0 row 8, 6.1.5)", () => {
  const exposing = status({ status: "exposing", exposing: true });

  it("is disabled with the limitation and the remaining estimate", () => {
    expect(canAbortExposure(ctx({ status: exposing }), 78_000)).toEqual(
      no(`Not supported by this camera driver. The exposure ends in about ${formatDuration(78_000)}.`),
    );
  });

  it.each([
    ["no estimate", undefined, no(REASONS.unsupported)],
    ["a finished estimate", 0, no(REASONS.unsupported)],
    ["an unknown estimate", null, no(REASONS.unsupported)],
  ] as const)("says only the limitation with %s", (_name, remaining, expected) => {
    expect(canAbortExposure(ctx({ status: exposing }), remaining)).toEqual(expected);
  });

  it.each([
    ["open bulb", { status: status({ exposing: true, exposure_abortable: true, capture_actions: ["camera.abort_exposure"] }), camera: descriptor({}, { supports_exposure_abort: true }) }, ok],
    ["missing action", { status: exposing, camera: descriptor({}, { supports_exposure_abort: true }) }, no(REASONS.unsupported)],
    ["timed", { status: status({ exposing: true, capture_actions: ["camera.abort_exposure"] }), camera: descriptor({}, { supports_exposure_abort: true }) }, no("No open bulb shutter. Timed exposures cannot be cut short")],
    ["no observed open exposure", { status: undefined, camera: descriptor({}, { supports_exposure_abort: true }) }, no(REASONS.unsupported)],
    ["no transport", { transport: null }, no(REASONS.noTransport)],
    ["fresh status with no camera", { status: status(null) }, no(REASONS.noCamera)],
    ["no descriptor", { camera: null }, no(REASONS.descriptorMissing)],
  ] satisfies Array<[string, Partial<CapabilityInputs>, Capability]>)("%s", (_name, inputs, expected) => {
    expect(canAbortExposure(ctx(inputs))).toEqual(expected);
  });
});

describe("reasons follow plan 4.4", () => {
  const BANNED = /^(nominal|running|streaming|online|offline|active|ready|ok)$/i;

  it("never uses a banned word on its own", () => {
    const words = Object.values(REASONS).map((reason) => (typeof reason === "string" ? reason : reason("x", undefined, true)));
    for (const reason of words) expect(reason).not.toMatch(BANNED);
  });
});
