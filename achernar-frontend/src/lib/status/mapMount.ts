/*
 * Mount tracking and park state (redesign plan 4.3, mount row).
 *
 * Both booleans are tri-state: `null` means never read from hardware. The
 * existing "Tracking unknown" / "Park state unknown" wording is kept verbatim
 * (plan 4.4). Tracking is motion, so it is Active (plan 4.2 rule 3).
 */

import type { MountBlock } from "@/types/achernar";
import type { StatusView } from "./statusView";

export function mapMountTracking(tracking: MountBlock["tracking"] | undefined): StatusView {
  if (tracking === true) return { level: "active", label: "Tracking" };
  if (tracking === false) return { level: "standby", label: "Tracking off" };
  return { level: "unknown", label: "Tracking unknown" };
}

export function mapMountPark(parked: MountBlock["parked"]): StatusView {
  if (parked === true) return { level: "standby", label: "Parked" };
  if (parked === false) return { level: "standby", label: "Unparked" };
  return { level: "unknown", label: "Park state unknown" };
}
