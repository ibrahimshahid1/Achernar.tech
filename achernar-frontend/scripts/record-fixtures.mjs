#!/usr/bin/env node
/*
 * Records real daemon payloads for the Playwright scenario fixtures
 * (redesign plan 9.2). Read-only: it issues GET requests and, with
 * --frame, reads one binary frame from the /camera/stream WebSocket. It
 * never sends a command, so it cannot move or reconfigure hardware.
 *
 *   node scripts/record-fixtures.mjs --name r50-streaming [--base http://127.0.0.1:3030] [--frame]
 *
 * Writes e2e/fixtures/recorded/<name>.json (and <name>.frame.bin with
 * --frame). Scenario variants derived from a recording live in
 * e2e/fixtures/scenarios.ts, which lists every field each variant changes.
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const arg = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const name = arg("--name", null);
const base = arg("--base", "http://127.0.0.1:3030").replace(/\/$/, "");
const wantFrame = args.includes("--frame");
if (!name || !/^[a-z0-9][a-z0-9-]*$/.test(name)) {
  console.error("usage: record-fixtures.mjs --name <kebab-name> [--base URL] [--frame]");
  process.exit(2);
}

const ROUTES = {
  status: "status",
  camera: "camera",
  cameraFormats: "camera/formats",
  cameraParameters: "camera/parameters",
  drivers: "drivers",
  commands: "commands",
};

async function get(path) {
  const res = await fetch(`${base}/api/v1/${path}`, { signal: AbortSignal.timeout(10_000) });
  const text = await res.text();
  let body;
  try { body = JSON.parse(text); } catch { body = text; }
  return { status: res.status, body };
}

async function frame() {
  const ws = new WebSocket(`${base.replace(/^http/, "ws")}/api/v1/camera/stream`);
  ws.binaryType = "arraybuffer";
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { ws.close(); reject(new Error("no frame within 10 s")); }, 10_000);
    ws.onmessage = (event) => {
      if (typeof event.data === "string") return;
      clearTimeout(timer);
      ws.close();
      resolve(Buffer.from(event.data));
    };
    ws.onerror = () => { clearTimeout(timer); reject(new Error("stream socket failed")); };
  });
}

const out = { recordedAt: new Date().toISOString(), base, responses: {} };
for (const [key, path] of Object.entries(ROUTES)) {
  try {
    out.responses[key] = await get(path);
  } catch (error) {
    out.responses[key] = { status: null, error: String(error) };
  }
}

const dir = join(dirname(fileURLToPath(import.meta.url)), "..", "e2e", "fixtures", "recorded");
mkdirSync(dir, { recursive: true });
writeFileSync(join(dir, `${name}.json`), `${JSON.stringify(out, null, 2)}\n`);
console.log(`wrote ${name}.json: ${Object.entries(out.responses).map(([k, v]) => `${k} ${v.status}`).join(", ")}`);

if (wantFrame) {
  const bytes = await frame();
  writeFileSync(join(dir, `${name}.frame.bin`), bytes);
  console.log(`wrote ${name}.frame.bin (${bytes.length} bytes)`);
}
