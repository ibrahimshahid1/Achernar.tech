/*
 * Scenario fixtures for the Playwright checks (redesign plan 9.2).
 *
 * Every scenario starts from a recording made by scripts/record-fixtures.mjs
 * against the real daemon and lists, in `derived`, each field it changes.
 * `installScenario` answers both transports from the same data: the daemon's
 * own routes (`/api/v1/<path>`, mapped through the recorded command
 * registry) and the Django relay (`POST /api/equipment/command/`).
 *
 * The R50 variants start from `r50-streaming`, recorded on 2026-11-24 with a
 * Canon EOS R50 on gphoto2 in live view (ISO 100, shutter 1 s). Its frame is
 * not committed (it showed the room); the stream socket sends the generated
 * FRAME_JPEG in the recorded packet layout instead.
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

export interface R50Options {
  streaming?: boolean;
  activity?: string;
  driverId?: string;
  progress?: number;
  /** Not a daemon field (no exposure duration in /status); S4 needs a total. */
  exposureS?: number;
  lastError?: string | null;
  /** A connected focuser (a motion device, so Stop is enabled). */
  focuser?: boolean;
}

/**
 * S1 and its relatives: the R50 exactly as recorded (streaming, nothing else
 * connected), with each option's changes listed in `derived`.
 */
export function r50Scenario(options: R50Options = {}): Scenario {
  const rec = loadRecording("r50-streaming");
  const status = clone(rec.responses.status.body) as Json;
  const camera = status.camera as Json;
  const health = (status.device_health ?? {}) as Record<string, Json>;
  const descriptor = clone(rec.responses.camera.body) as Json;
  const derived: string[] = [];

  const streaming = options.streaming ?? true;
  const activity = options.activity ?? (streaming ? "streaming" : "idle");
  if (!streaming) {
    camera.streaming = false;
    descriptor.streaming = false;
    descriptor.active_format_index = null;
    derived.push("status.camera.streaming and camera.descriptor.streaming: false; camera.descriptor.active_format_index: null");
  }
  if (activity !== "streaming") {
    camera.status = activity;
    descriptor.activity = activity;
    derived.push(`status.camera.status and camera.descriptor.activity: ${activity}`);
  }
  if (activity === "exposing") {
    camera.exposing = true;
    (status.busy as Json).exposing = true;
    derived.push("status.camera.exposing and status.busy.exposing: true");
  }
  if (options.driverId && options.driverId !== "gphoto2") {
    const name = options.driverId === "sim" ? "Simulator" : camera.name;
    camera.driver_id = descriptor.driver_id = options.driverId;
    camera.name = descriptor.name = name;
    (descriptor.capabilities as Json).supports_dedicated_still = false;
    derived.push(`status.camera and camera.descriptor: driver_id ${options.driverId}, name ${String(name)}, no dedicated still`);
  }
  if (options.progress !== undefined) {
    camera.progress = options.progress;
    descriptor.exposure_progress = options.progress;
    derived.push(`status.camera.progress and camera.descriptor.exposure_progress: ${options.progress}`);
  }
  if (options.exposureS !== undefined) {
    camera.exposure_s = options.exposureS;
    derived.push(`status.camera.exposure_s: ${options.exposureS} (not a daemon field)`);
  }
  if (options.lastError) {
    camera.last_error = descriptor.last_error = options.lastError;
    health.camera = { ...health.camera, last_error: options.lastError };
    derived.push(`status.camera, status.device_health.camera and camera.descriptor last_error: ${options.lastError}`);
  }
  if (options.focuser) {
    status.focuser = { connected: true, connection_id: "foc-fixture", position: 12450, moving: false, absolute: true, max_range: 50000, temperature: null };
    health.focuser = { ...health.focuser, connected: true, connection_id: "foc-fixture", status: "connected" };
    derived.push("status.focuser and status.device_health.focuser: a connected absolute focuser");
  }

  return {
    name: `r50${streaming ? "-streaming" : ""}${options.driverId === "sim" ? "-sim" : ""}${activity === "error" ? "-error" : ""}`,
    derived,
    status,
    replies: {
      "camera.descriptor": { status: 200, body: descriptor },
      "camera.formats": rec.responses.cameraFormats,
      "camera.parameters": rec.responses.cameraParameters,
      "drivers.capabilities": rec.responses.drivers,
      commands: rec.responses.commands,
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
export async function installScenario(page: Page, scenario: Scenario, apiOrigin = "http://127.0.0.1:9"): Promise<ScenarioControl> {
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
  await page.route(`${apiOrigin}/api/v1/**`, async (route) => {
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
  await page.route(`${apiOrigin}/api/equipment/command/`, async (route) => {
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
