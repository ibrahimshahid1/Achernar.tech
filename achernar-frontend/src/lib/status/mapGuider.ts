/*
 * Guider (redesign plan 4.3, guiding row; daemon `telemetry.rs`).
 *
 * `/status` sends `guiding` (and `guider`) as `null` while no guider is
 * connected: a zeroed RMS block would be a measurement of nothing.
 */

import type { GuidingBlock } from "@/types/achernar";
import type { StatusView } from "./statusView";

export function mapGuider(guiding: GuidingBlock | null | undefined): StatusView {
  if (guiding === null || guiding === undefined) return { level: "not-configured", label: "No guider" };
  if (guiding.connected !== true) return { level: "off", label: "Disconnected" };
  // PHD2's AppState; the worker's link is a separate chip.
  switch (guiding.state) {
    case "guiding":
      return { level: "active", label: "Guiding" };
    case "calibrating":
      return { level: "active", label: "Calibrating" };
    case "looping":
      return { level: "active", label: "Looping exposures" };
    case "selected":
      return { level: "standby", label: "Star selected" };
    case "paused":
      return { level: "standby", label: "Paused" };
    case "stopped":
      return { level: "standby", label: "Stopped" };
    case "lost_lock":
      return { level: "serious", label: "Star lost" };
    default:
      return { level: "unknown", label: "Guider state unknown" };
  }
}
