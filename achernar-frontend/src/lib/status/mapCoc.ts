/*
 * COC shadow model (redesign plan 4.2 rule 6, 4.3 COC status and "Shadow
 * only" rows; daemon `vision/coc_shadow.rs` `snapshot()`).
 *
 * Statuses: `disabled`, `waiting_for_frame`, `ready`, `unavailable`, each with
 * an optional `reason`. The freshness of a sample is `freshCocSample`'s job.
 */

import type { CocStatus } from "@/api/coc";
import { reasonText, withReason, type AutomationTag, type StatusView } from "./statusView";

export function mapCocStatus(status: Pick<CocStatus, "status" | "reason">): StatusView {
  switch (status.status) {
    case "ready":
      return { level: "standby", label: "Ready (shadow)" };
    case "disabled":
      return { level: "off", label: "Inference off" };
    case "waiting_for_frame": {
      // The daemon says what is missing ("Connect a camera and start rendered RGB live view").
      const detail = reasonText(status.reason);
      return { level: "active", label: "Waiting for frame", ...(detail === null ? {} : { detail }) };
    }
    case "unavailable":
      return { level: "unsupported", label: withReason("Unavailable", status.reason) };
    default:
      return { level: "unknown", label: `COC status not recognised: ${status.status}` };
  }
}

const SHADOW: AutomationTag = { kind: "automation-tag", label: "SHADOW" };

/**
 * The outlined SHADOW tag, only when the contract says `shadow_only: true`
 * (the `api/coc.ts` contract check stays the gate). Not a severity.
 */
export function shadowTag(contract: { shadow_only?: unknown } | null | undefined): AutomationTag | null {
  return contract?.shadow_only === true ? SHADOW : null;
}
