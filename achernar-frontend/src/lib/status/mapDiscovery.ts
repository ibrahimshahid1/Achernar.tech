/*
 * Discovery probe outcomes (redesign plan 4.3, camera probe and auxiliary
 * probe rows; daemon `hardware/discovery.rs`).
 *
 * "Empty" (nothing attached) and "failed" (the probe itself errored) stay
 * distinct. An auxiliary device is only reported by an Alpaca server; it is
 * verified present on connect, so "reported" is Standby, never Normal.
 */

import type { DeviceDiscoveryProbe, DiscoveryProbe } from "@/api/achernar";
import { withReason, type StatusView } from "./statusView";

function unrecognised(status: string): StatusView {
  return { level: "unknown", label: `Probe status not recognised: ${status}` };
}

/** One camera driver probe. */
export function mapCameraProbe(probe: Pick<DiscoveryProbe, "status" | "device_count" | "detail">): StatusView {
  switch (probe.status) {
    case "found":
      return { level: "standby", label: `Found ${probe.device_count}` };
    case "empty":
      return { level: "off", label: "None found" };
    case "not_compiled":
      return { level: "unsupported", label: "Not in this daemon build" };
    case "failed":
      return { level: "caution", label: withReason("Probe failed", probe.detail) };
    case "timeout":
      return { level: "caution", label: "Probe timed out" };
    case "skipped":
      return { level: "off", label: withReason("Skipped", probe.detail) };
    default:
      return unrecognised(String(probe.status));
  }
}

/** One auxiliary (Alpaca server, PHD2) probe. */
export function mapAuxiliaryProbe(
  probe: Pick<DeviceDiscoveryProbe, "status" | "driver_id" | "detail">,
): StatusView {
  switch (probe.status) {
    case "reported":
      return { level: "standby", label: "Reported by server, not verified present" };
    case "empty":
      return { level: "off", label: "Server lists none" };
    case "failed":
      return { level: "caution", label: withReason("Failed", probe.detail) };
    case "manual_required":
      // The daemon also sends this for the PHD2 guider, which is addressed by host:port.
      return {
        level: "not-configured",
        label: probe.driver_id === "phd2" ? "Manual setup (PHD2 host:port)" : "Manual setup (INDI/serial)",
      };
    case "unavailable":
      return { level: "unsupported", label: "Unavailable in this daemon build" };
    default:
      return unrecognised(probe.status);
  }
}
