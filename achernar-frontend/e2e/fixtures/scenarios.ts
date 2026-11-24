/*
 * Scenario fixtures for the Playwright checks (redesign plan 9.2).
 *
 * Every scenario starts from a recording made by scripts/record-fixtures.mjs
 * against the real daemon and lists, in `derived`, each field it changes.
 * `installScenario` answers both transports from the same data: the daemon's
 * own routes (`/api/v1/<path>`, mapped through the recorded command
 * registry) and the Django relay (`POST /api/equipment/command/`).
 *
 * The R50 variants are derived from the idle recording with the field names
 * the daemon uses for a gphoto2 body (`api/camera.rs` option_name and
 * parameter_group: `iso` and `shutter` are acquisition selections). Replace
 * them with an `r50-streaming` recording when the camera is attached.
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Page, Route, WebSocketRoute } from "@playwright/test";

type Json = Record<string, unknown>;

export interface Reply {
  status: number;
  body: unknown;
}

interface Recording {
  recordedAt: string;
  responses: Record<"status" | "camera" | "cameraFormats" | "cameraParameters" | "drivers" | "commands", Reply>;
}

interface CommandSpec {
  name: string;
  method: string;
  path: string;
}

export interface Scenario {
  name: string;
  /** Plan 9.2: every field this scenario changed from its recording. */
  derived: string[];
  /** `equipment.status`; "fail" refuses the connection. */
  status: Json | "fail";
  /** Delay before answering `equipment.status`, ms (S6: relay slows to 6 s). */
  statusDelayMs?: number;
  replies: Partial<Record<string, Reply | "fail">>;
  /** A JPEG for `camera.snapshot` and the stream socket. */
  frameJpeg?: Buffer;
}

const here = dirname(fileURLToPath(import.meta.url));

export function loadRecording(name: string): Recording {
  return JSON.parse(readFileSync(join(here, "recorded", `${name}.json`), "utf8")) as Recording;
}

const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

/** The idle daemon exactly as recorded: no camera, nothing connected. */
export function idleScenario(): Scenario {
  const rec = loadRecording("idle-no-camera");
  return {
    name: "idle",
    derived: [],
    status: clone(rec.responses.status.body) as Json,
    replies: {
      "camera.descriptor": rec.responses.camera,
      "camera.formats": rec.responses.cameraFormats,
      "camera.parameters": rec.responses.cameraParameters,
      "drivers.capabilities": rec.responses.drivers,
      commands: rec.responses.commands,
    },
  };
}

const R50_CONNECTION = "cam-r50-fixture";

const R50_FORMATS = [
  { index: 0, id: "liveview-mjpeg", format: "MJPEG", width: 960, height: 640, bin: 1, framerate: 30, mode: "liveview", previewable: true, capture_supported: false },
  { index: 1, id: "still-jpeg", format: "JPEG", width: 6000, height: 4000, bin: 1, framerate: 0, mode: "still", previewable: false, capture_supported: true },
];

const ISO_CHOICES = ["Auto", "100", "200", "400", "800", "1600", "3200", "6400"];
const SHUTTER_CHOICES = ["1/125", "1/60", "1/30", "1/15", "1/8", "1/4", "1/2", "1", "2", "4", "8", "15", "30"];

const R50_CONTROLS = [
  { name: "iso", label: "ISO", kind: "selection", read_only: false, min: 0, max: ISO_CHOICES.length - 1, step: 1, default: 0, current: 4, choices: ISO_CHOICES, current_value: 800, group: "acquisition" },
  { name: "shutter", label: "Shutter", kind: "selection", read_only: false, min: 0, max: SHUTTER_CHOICES.length - 1, step: 1, default: 0, current: 9, choices: SHUTTER_CHOICES, current_value: 4, group: "acquisition" },
  { name: "keep_images", label: "Keep images", kind: "bool", read_only: false, min: 0, max: 1, step: 1, default: 1, current: 1, choices: [], group: "advanced" },
];

export interface R50Options {
  streaming?: boolean;
  activity?: string;
  driverId?: string;
  progress?: number;
  exposureS?: number;
  lastError?: string | null;
  /** A connected focuser (a motion device, so Stop is enabled). */
  focuser?: boolean;
}

/**
 * S1 and its relatives: a gphoto2 body connected, mount, focuser and filter
 * wheel absent, as the idle recording shows them.
 */
export function r50Scenario(options: R50Options = {}): Scenario {
  const base = idleScenario();
  const streaming = options.streaming ?? true;
  const activity = options.activity ?? (streaming ? "streaming" : "idle");
  const driverId = options.driverId ?? "gphoto2";
  const status = base.status as Json;
  const camera: Json = {
    name: driverId === "sim" ? "Simulator" : "Canon EOS R50",
    connected: true,
    connection_id: R50_CONNECTION,
    driver_id: driverId,
    device_index: 0,
    cooling: false,
    temperature: null,
    status: activity,
    last_error: options.lastError ?? null,
    exposing: activity === "exposing",
    streaming,
    ...(options.progress !== undefined ? { progress: options.progress } : {}),
    ...(options.exposureS !== undefined ? { exposure_s: options.exposureS } : {}),
  };
  status.camera = camera;
  const health = (status.device_health ?? {}) as Record<string, Json>;
  health.camera = { ...health.camera, connected: true, connection_id: R50_CONNECTION, status: "connected", last_error: options.lastError ?? null };
  if (activity === "exposing") (status.busy as Json).exposing = true;
  if (options.focuser) {
    status.focuser = { connected: true, connection_id: "foc-fixture", position: 12450, moving: false, absolute: true, max_range: 50000, temperature: null };
    health.focuser = { ...health.focuser, connected: true, connection_id: "foc-fixture", status: "connected" };
  }

  const descriptor: Json = {
    connected: true,
    connection_id: R50_CONNECTION,
    name: camera.name,
    driver_id: driverId,
    device_index: 0,
    hardware_id: null,
    activity,
    streaming,
    active_format_index: streaming ? 0 : null,
    operation_id: null,
    exposure_progress: options.progress ?? null,
    temperature_c: null,
    cooler_on: null,
    last_error: options.lastError ?? null,
    capabilities: {
      supports_stream: true,
      supports_dedicated_still: driverId === "gphoto2",
      supports_exposure_abort: false,
      supports_cooling: false,
      supports_temperature: false,
      supports_hardware_binning: false,
      supports_roi: false,
    },
    formats: R50_FORMATS,
    controls: R50_CONTROLS,
    latest_frame: null,
  };

  return {
    ...base,
    name: `r50${streaming ? "-streaming" : ""}${driverId === "sim" ? "-sim" : ""}${activity === "error" ? "-error" : ""}`,
    derived: [
      "status.camera: a connected gphoto2 body (name, connection_id, driver_id, device_index, status, streaming, exposing, progress, exposure_s, last_error)",
      "status.device_health.camera: connected with the same connection_id",
      ...(activity === "exposing" ? ["status.busy.exposing: true"] : []),
      ...(options.focuser ? ["status.focuser and status.device_health.focuser: a connected absolute focuser"] : []),
      "camera.descriptor, camera.formats, camera.parameters: an R50-like body (MJPEG 960×640 live view, JPEG still; iso and shutter selections; keep_images)",
    ],
    status,
    replies: {
      ...base.replies,
      "camera.descriptor": { status: 200, body: descriptor },
      "camera.formats": { status: 200, body: R50_FORMATS },
      "camera.parameters": { status: 200, body: R50_CONTROLS },
    },
  };
}

/** A 960×640 test frame (generated: dark gradient, a grid of bright points, a red corner marker). */
export const FRAME_JPEG = readFileSync(join(here, "frame-960x640.jpg"));

function json(route: Route, reply: Reply) {
  return route.fulfill({ status: reply.status, contentType: "application/json", body: JSON.stringify(reply.body) });
}

export interface ScenarioControl {
  /** Swap the scenario mid-test (the next poll answers from it). */
  set(next: Scenario): void;
  /** Actions the page sent, in order (`equipment.status` excluded). */
  sent: Array<{ action: string; payload: unknown }>;
}

/**
 * Answers the daemon and relay routes from `scenario`. The e2e build points
 * every daemon and relay URL at http://127.0.0.1:9, so nothing reaches
 * real hardware either way.
 */
export async function installScenario(page: Page, scenario: Scenario): Promise<ScenarioControl> {
  let current = scenario;
  const sent: ScenarioControl["sent"] = [];
  const specs = () => ((current.replies.commands as Reply | undefined)?.body ?? []) as CommandSpec[];

  const answer = async (action: string, payload: unknown): Promise<Reply | "fail"> => {
    if (action === "equipment.status") {
      if (current.statusDelayMs) await new Promise((r) => setTimeout(r, current.statusDelayMs));
      return current.status === "fail" ? "fail" : { status: 200, body: current.status };
    }
    sent.push({ action, payload });
    if (action === "camera.snapshot" && current.frameJpeg) {
      return { status: 200, body: { status: "ok", format: "MJPEG", mime_type: "image/jpeg", width: 960, height: 640, frame_counter: Date.now(), timestamp: Date.now() / 1000, data_base64: current.frameJpeg.toString("base64") } };
    }
    return current.replies[action] ?? { status: 200, body: { status: "ok" } };
  };

  // The daemon's own API.
  await page.route("http://127.0.0.1:9/api/v1/**", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname.replace(/^\/api\/v1\//, "");
    const method = route.request().method();
    const action = path === "commands"
      ? "commands"
      : specs().find((s) => s.path === path && s.method === method)?.name ?? `${method} ${path}`;
    const reply = await answer(action, route.request().postDataJSON?.() ?? null);
    if (reply === "fail") return route.abort("connectionrefused");
    return json(route, reply);
  });

  // The Django relay.
  await page.route("http://127.0.0.1:9/api/equipment/command/", async (route) => {
    const body = (route.request().postDataJSON() ?? {}) as { action?: string; payload?: unknown };
    const reply = await answer(body.action ?? "", body.payload ?? null);
    if (reply === "fail") return route.abort("connectionrefused");
    if (reply.status >= 400) {
      const err = (reply.body as { error?: { code?: string; message?: string } } | null)?.error;
      return json(route, { status: 200, body: { type: "COMMAND_RESULT", ok: false, error: err?.code ? `${err.code}: ${err.message ?? ""}` : String(err?.message ?? "failed") } });
    }
    return json(route, { status: 200, body: { type: "COMMAND_RESULT", ok: true, payload: reply.body } });
  });

  return { set: (next) => { current = next; }, sent };
}

// ── Preview and telemetry sockets ────────────────────────────────────────

export const PREVIEW_WS = "ws://127.0.0.1:9/api/v1/camera/stream";
export const TELEMETRY_WS = "ws://127.0.0.1:9/ws/telemetry";
export const ANALYSIS_REASON = "preview stream format MJPEG is not analysable";

/** The daemon's binary preview packet: width, height, timestamp (ms, u64), format code, then the JPEG. */
export function framePacket(jpeg: Buffer, timestampMs: number, width = 960, height = 640): Buffer {
  const header = Buffer.alloc(20);
  header.writeUInt32LE(width, 0);
  header.writeUInt32LE(height, 4);
  header.writeBigUInt64LE(BigInt(Math.round(timestampMs)), 8);
  header.writeUInt32LE(1, 16);
  return Buffer.concat([header, jpeg]);
}

/**
 * Streams FRAME_JPEG at ~30 fps on the preview socket. `offsetMs` shifts the
 * source timestamps (S12: a source clock 4.2 s ahead of this device).
 */
export async function streamFrames(page: Page, options: { offsetMs?: number } = {}): Promise<{ stop(): void }> {
  let stopped = false;
  await page.routeWebSocket(PREVIEW_WS, (ws: WebSocketRoute) => {
    if (stopped) return ws.close();
    const timer = setInterval(() => {
      if (stopped) {
        clearInterval(timer);
        ws.close();
        return;
      }
      ws.send(framePacket(FRAME_JPEG, Date.now() + (options.offsetMs ?? 0)));
    }, 33);
    ws.onClose(() => clearInterval(timer));
  });
  return { stop: () => { stopped = true; } };
}

/** The telemetry socket, sending AnalysisUnavailable observations once a second (the R50's preview). */
export async function analysisUnavailableFeed(page: Page): Promise<void> {
  await page.routeWebSocket(TELEMETRY_WS, (ws: WebSocketRoute) => {
    const send = () => ws.send(JSON.stringify({
      type: "VISION_UPDATE",
      observation: { timestamp: new Date().toISOString(), status: "AnalysisUnavailable", analysis_unavailable_reason: ANALYSIS_REASON },
    }));
    send();
    const timer = setInterval(send, 1000);
    ws.onClose(() => clearInterval(timer));
  });
}
