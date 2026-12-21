import { create } from "zustand";
import { env } from "../env";
import { getHardwareTransport } from "./runtime";

const RIG_KEY = "achernar.relay-rig";

export function relayTransportConfigured(): boolean {
  return getHardwareTransport() === "django" && !env.enableBrowserDirectDaemon;
}

function storedRelayRig(): string | null {
  try {
    return typeof window === "undefined" ? null : window.sessionStorage.getItem(RIG_KEY);
  } catch {
    return null;
  }
}

const pageRelayRig = storedRelayRig();

export function selectedRelayDaemonId(): string | null {
  return relayTransportConfigured() ? pageRelayRig : null;
}

/** A full reload drops every observer, cache and in-flight read keyed to the previous rig. */
export function switchRelayRig(daemonId: string | null): void {
  if (daemonId === pageRelayRig) return;
  if (daemonId) window.sessionStorage.setItem(RIG_KEY, daemonId);
  else window.sessionStorage.removeItem(RIG_KEY);
  window.location.reload();
}

export function relayInterlockApplies(): boolean {
  if (typeof window === "undefined" || !relayTransportConfigured()) return false;
  const host = window.location.hostname;
  return host !== "localhost" && host !== "localhost." && host !== "[::1]" && !/^127(?:\.\d{1,3}){3}$/.test(host);
}

export const useRelayControl = create<{ enabled: boolean }>(() => ({ enabled: false }));

export function relayControlEnabled(): boolean {
  return !relayInterlockApplies() || useRelayControl.getState().enabled;
}

/** Read-only commands and stopping paths are always available in view-only mode. */
const VIEW_ONLY_ACTIONS = new Set([
  "equipment.status", "equipment.events", "equipment.resume_blocks", "drivers.capabilities",
  "camera.descriptor", "camera.formats", "camera.parameters", "camera.capture_result", "camera.snapshot",
  "mount.descriptor", "focuser.descriptor", "focuser.position", "filter_wheel.descriptor", "guider.descriptor",
  "weather.status", "safety.status", "coc.status",
  "equipment.estop", "camera.abort", "camera.abort_exposure", "camera.stop_stream",
  "mount.abort", "focuser.abort", "filter_wheel.abort", "guider.stop",
]);

export function relayActionEnabled(action: string): boolean {
  return relayControlEnabled() || VIEW_ONLY_ACTIONS.has(action);
}
