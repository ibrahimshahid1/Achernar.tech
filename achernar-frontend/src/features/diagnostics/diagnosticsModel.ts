import { env } from "@/env";
import type { ActivityRow } from "@/features/observe/history/activityModel";

export function percentile(samples: readonly number[], fraction: number): number | null {
  if (!samples.length) return null;
  const sorted = [...samples].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(sorted.length * fraction) - 1)];
}

export function describeOffset(offset: number | null): string {
  if (offset === null) return "Waiting for preview timestamps";
  const seconds = (Math.abs(offset) / 1000).toFixed(2);
  if (offset === 0) return "0.00 s";
  return `${seconds} s · rig timestamps ${offset < 0 ? "ahead of" : "behind"} this device`;
}

function displayUrl(raw: string) {
  if (!raw) return "—";
  try {
    const url = new URL(raw, window.location.href);
    // Query parameters and fragments may hold connection credentials.
    url.username = "";
    url.password = "";
    url.search = "";
    url.hash = "";
    return url.href;
  } catch {
    return "Invalid URL";
  }
}

export function effectiveEndpoints() {
  return {
    VITE_DAEMON_URL: displayUrl(env.daemonApiBase),
    VITE_DAEMON_WS: displayUrl(env.daemonWsUrl),
    VITE_CLOUD_API: displayUrl(env.cloudApiBase),
    VITE_CLOUD_WS: displayUrl(env.cloudWsUrl),
    VITE_CAMERA_PREVIEW_WS: displayUrl(env.cameraPreviewWs),
  };
}

/** Export browser event metadata. Free-form third-party messages stay in the UI. */
export function diagnosticActivityExport(rows: readonly ActivityRow[]) {
  return rows.map(({ at, source, device, action, level }) => ({
    at,
    source,
    device: device && /^[a-z_]+$/.test(device) ? device : null,
    action: source === "Command" && /^[a-z_]+\.[a-z_]+$/.test(action) ? action : source.toLowerCase(),
    level,
  }));
}
