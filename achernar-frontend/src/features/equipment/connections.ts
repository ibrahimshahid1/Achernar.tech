import type { DiscoverableEquipment as Kind } from "@/api/achernar";
import type { EquipmentState } from "@/types/achernar";
import { deviceBlock, kindSpec } from "@/components/hardwareDeviceSelection";

// In-memory only. A replacement connection, even of the same kind, must not
// inherit the address of a device connected earlier in the page session.
const known = new Map<Kind, { id: string; daemon: string; payload: Record<string, unknown> }>();
const rig = (state: EquipmentState) => JSON.stringify([state.daemon_id, state.hardware_id]);
export function rememberConnection(kind: Kind, payload: Record<string, unknown>, state: EquipmentState | undefined) {
  const id = deviceBlock(state, kindSpec(kind)!)?.connection_id;
  if (state && id) known.set(kind, { id, daemon: rig(state), payload });
}
export function reconnectPayload(kind: Kind, state: EquipmentState) {
  const entry = known.get(kind);
  if (!entry || rig(state) !== entry.daemon) return;
  const id = deviceBlock(state, kindSpec(kind)!)?.connection_id;
  if (id && entry.id !== id) return;
  return entry.payload;
}
export function forgetConnection(kind: Kind) {
  known.delete(kind);
}
