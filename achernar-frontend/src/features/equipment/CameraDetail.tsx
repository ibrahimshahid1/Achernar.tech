import { Link } from "react-router-dom";
import { useCameraDescriptor } from "@/lib/camera/cameraSession";
import { Section, Facts } from "./Controls";
import { yesNo } from "@/lib/equipmentView";

const labels: Record<string, string> = {
  supports_stream: "Live view stream",
  supports_dedicated_still: "Dedicated still capture",
  supports_exposure_abort: "Exposure abort",
  supports_cooling: "Cooling",
  supports_temperature: "Sensor temperature",
  supports_hardware_binning: "Hardware binning",
  supports_roi: "Region of interest",
};

export function CameraDetail() {
  const { descriptor: d, error } = useCameraDescriptor();
  if (!d || !d.capabilities || !Array.isArray(d.controls) || !Array.isArray(d.formats))
    return <p>{error ?? "Reading camera descriptor…"}</p>;
  const groups: Record<string, number> = {};
  for (const c of d.controls) {
    const g = c.group ?? "acquisition";
    groups[g] = (groups[g] ?? 0) + 1;
  }
  return (
    <>
      <Section title="Capabilities">
        <Facts
          rows={Object.fromEntries(
            Object.entries(d.capabilities).map(([key, v]) => [
              labels[key] ?? key.replace("supports_", "").replaceAll("_", " "),
              v == null
                ? "Unknown"
                : v
                  ? key === "supports_exposure_abort" && d.driver_id === "gphoto2"
                    ? "Bulb only"
                    : "Supported"
                  : "Unsupported by driver",
            ]),
          )}
        />
      </Section>
      <Section title="Formats">
        <div className="overflow-x-auto">
          <table className="w-full text-start text-sm tabular-nums">
            <thead>
              <tr>
                {["#", "Format", "Size", "Bin", "Mode", "Preview", "Capture", "Max fps"].map((h) => (
                  <th key={h} className="pe-2 text-start">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {d.formats.map((f) => (
                <tr key={f.index} className="border-t border-border-subtle">
                  {[
                    f.index,
                    f.format,
                    f.width + "×" + f.height,
                    f.bin,
                    f.mode,
                    yesNo(f.previewable),
                    yesNo(f.capture_supported),
                    f.framerate > 0 ? f.framerate : "—",
                  ].map((v, i) => (
                    <td className="whitespace-nowrap py-1 pe-2" key={i}>
                      {v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
      <Section title={"Controls · " + d.controls.length}>
        <Facts rows={groups} />
        <Link to="/observe?panel=camera" className="text-link underline">
          Observe › Camera
        </Link>
        <Link to="/observe?panel=capture" className="text-link underline">
          Observe › Capture
        </Link>
        <Link to="/legacy" className="text-link underline">
          Cloud validation · legacy console
        </Link>
      </Section>
    </>
  );
}
