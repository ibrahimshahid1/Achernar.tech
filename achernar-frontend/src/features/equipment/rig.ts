import type { DiscoverableEquipment as Kind } from "@/api/achernar";
import { DEVICE_KINDS, deviceBlock, deviceLinkState, type DeviceKindSpec } from "@/lib/status/rigDevices";
import type { EquipmentState } from "@/types/achernar";
import { healthByKind, type SessionFacts } from "@/shell/alertFeed";
import { deviceView } from "@/shell/statusViews";

const order: Kind[] = ["camera", "mount", "focuser", "filter_wheel", "guider", "weather", "safety_monitor"];
export const devices = [...DEVICE_KINDS].sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind));
export const slug = (kind: Kind) => kind.replaceAll("_", "-");
export const devicePath = (kind: Kind) => "/equipment/" + slug(kind);

export function projectDevice(spec: DeviceKindSpec, data: EquipmentState | undefined, facts: SessionFacts) {
  const { kind } = spec;
  const block = deviceBlock(data, spec);
  const health = data && healthByKind(data)[kind];
  const link = deviceLinkState(block, health);
  const lost =
    !!data &&
    (link === "lost" ||
      (facts.connected[kind] === true && !block?.connected && !health?.connected && link !== "connecting"));
  const present = !!(
    block?.connected ||
    health?.connected ||
    lost ||
    link === "connecting" ||
    (!data && facts.connected[kind])
  );
  const driver = kind === "camera" ? data?.camera?.driver_id : block?.driver;
  const id = block?.connection_id ?? health?.connection_id;
  const error = health?.last_error ?? block?.reason ?? (kind === "camera" ? data?.camera?.last_error : null);
  const view = lost ? { level: "serious" as const, label: "Lost", detail: error } : deviceView(kind, data, facts);
  return { spec, kind, block, health, driver, id, lost, present, error, view };
}
export type Device = ReturnType<typeof projectDevice>;
