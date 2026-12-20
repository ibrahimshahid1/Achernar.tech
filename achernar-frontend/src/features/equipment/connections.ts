import type { DiscoverableEquipment as Kind } from "@/api/achernar";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { EquipmentState } from "@/types/achernar";
import { deviceBlock, kindSpec } from "@/components/hardwareDeviceSelection";

// In-memory only. A replacement connection, even of the same kind, must not
// inherit the address of a device connected earlier in the page session.
const known = new Map<Kind, { id: string; daemon: string; payload: Record<string, unknown> }>();
let unsubscribe: (() => void) | undefined;
function dropReplacedConnections({ data }: { data: EquipmentState | undefined }) {
  if (!data) return;
  for (const [kind, entry] of known) {
    const id = deviceBlock(data, kindSpec(kind)!)?.connection_id ?? data.device_health?.[kind]?.connection_id;
    if (rig(data) !== entry.daemon || (id && id !== entry.id)) forgetConnection(kind);
  }
}
const rig = (state: EquipmentState) => JSON.stringify([state.daemon_id, state.hardware_id]);
export function rememberConnection(kind: Kind, payload: Record<string, unknown>, state: EquipmentState | undefined) {
  const id = deviceBlock(state, kindSpec(kind)!)?.connection_id;
  if (state && id) {
    known.set(kind, { id, daemon: rig(state), payload });
    unsubscribe ??= useStatusStore.subscribe(dropReplacedConnections);
  }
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
  if (!known.size) {
    unsubscribe?.();
    unsubscribe = undefined;
  }
}
