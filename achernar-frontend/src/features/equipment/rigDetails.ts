import type { DiscoverableEquipment as Kind, CameraDescriptor } from "@/api/achernar";
import { frameLabel, hms, dms, num, yesNo } from "@/lib/equipmentView";
import type { EquipmentState } from "@/types/achernar";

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
