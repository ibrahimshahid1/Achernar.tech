/*
 * [Reconnect] (plan 4.3, 6.1.4, S16): the daemon refuses live view and
 * capture on a connection whose stream state is uncertain until a new
 * `connection_id` appears. Reconnect disconnects the camera, and once fresh
 * status shows it gone, connects it again with the same driver and index.
 *
 * Both halves are ordinary lifecycle records, so the Activity log, the
 * duplicate block and Verified · late apply to each. The connect is sent only
 * after the disconnect verified; anything else leaves the operator with the
 * disconnect's own outcome to act on.
 */

import { runAction, type RunHandle } from "@/lib/commands/runner";

export const RECONNECT_ACTIONS = ["equipment.disconnect", "equipment.connect"] as const;

export function reconnectPayload(driver: string, index: number | null): Record<string, unknown> {
  return index === null ? { equipment_type: "camera", driver } : { equipment_type: "camera", driver, index };
}

export function reconnectCamera(driver: string, index: number | null, confirmed = false): RunHandle {
  const disconnect = runAction("equipment.disconnect", {
    payload: { equipment_type: "camera" },
    subject: "camera disconnect",
    confirmed,
  });
  if (disconnect.ok) {
    void disconnect.done.then((record) => {
      if (record.state !== "verified" && record.state !== "verified-late") return;
      runAction("equipment.connect", {
        payload: reconnectPayload(driver, index),
        subject: "camera connect",
        // The operator asked for this connect by pressing Reconnect, and the
        // disconnect before it verified: an earlier uncertain connect cannot
        // still be holding the camera.
        confirmed: true,
      });
    });
  }
  return disconnect;
}
