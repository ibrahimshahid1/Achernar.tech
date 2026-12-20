import type { DiscoverableEquipment as Kind, CameraDescriptor } from "@/api/achernar";
import { DEVICE_KINDS, deviceBlock, deviceLinkState, type DeviceKindSpec } from "@/components/hardwareDeviceSelection";
import { frameLabel, hms, dms, num, yesNo } from "@/lib/equipmentView";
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

export function summary(kind: Kind, s: EquipmentState, descriptor: CameraDescriptor | null) {
  const m = s.mount,
    c = s.camera,
    f = s.focuser,
    g = s.guiding ?? s.guider;
  switch (kind) {
    case "camera": {
      const fmt = descriptor?.formats?.find((x) => x.index === descriptor.active_format_index);
      const frame = c?.latest_frame ?? fmt;
      return c?.streaming
        ? frame
          ? [
              frame.format,
              frame.width + "×" + frame.height,
              fmt && fmt.framerate > 0 ? "≤ " + fmt.framerate + " fps" : "",
            ].join(" ")
          : "Live view"
        : "Live view off";
    }
    case "mount":
      return m
        ? (m.frame ? frameLabel(m.frame) : "Unknown epoch") +
            " · " +
            hms(m.ra) +
            " " +
            dms(m.dec) +
            " · Tracking " +
            yesNo(m.tracking)
        : null;
    case "focuser":
      return f?.position != null && (f.absolute || f.position_source === "device")
        ? f.position + " steps"
        : "Position unknown";
    case "filter_wheel":
      return s.filter_wheel?.verified ? s.filter_wheel.filter : "Slot unverified";
    case "guider":
      return g?.rms_total != null ? "RMS " + num(g.rms_total, 2, "″") : g?.profile;
    case "weather":
      return num(s.weather?.temperature, 1, "°C") + " · " + num(s.weather?.humidity, 0, "%");
    case "safety_monitor":
      if (s.safety?.state === "unsafe") return "Unsafe";
      if (s.safety?.state !== "safe") return "Safety unknown";
      return s.safety_monitor?.is_safe == null ? "Safety unknown" : s.safety_monitor.is_safe ? "Safe" : "Unsafe";
  }
}
