import { expect, it } from "vitest";
import { EMPTY_SESSION_FACTS as empty } from "@/shell/alertFeed";
import { devices, slug, projectDevice } from "./rig";
it("maps all seven URL slugs and the R50-only rig", () => {
  expect(devices.map((s) => slug(s.kind))).toEqual([
    "camera",
    "mount",
    "focuser",
    "filter-wheel",
    "guider",
    "weather",
    "safety-monitor",
  ]);
  const data = {
    connected: true,
    camera: { connected: true, cooling: false, temperature: null, driver_id: "gphoto2" },
  };
  expect(
    devices
      .map((x) => projectDevice(x, data, empty))
      .filter((d) => d.present)
      .map((d) => d.kind),
  ).toEqual(["camera"]);
});
it("preserves a lost device and masks offline state", () => {
  const facts = { ...empty, connected: { focuser: true as const } };
  const spec = devices[2];
  const lost = projectDevice(
    spec,
    { connected: false, device_health: { focuser: { connected: false, last_error: "timed out" } } },
    facts,
  );
  expect(lost.view).toMatchObject({ label: "Lost", detail: "timed out" });
  expect(projectDevice(spec, undefined, facts)).toMatchObject({
    present: true,
    lost: false,
    view: { level: "unknown" },
  });
});
it("does not use the PHD2 state as link state", () => {
  const g = projectDevice(
    devices[4],
    { connected: true, guiding: { connected: true, state: "paused", driver: "sim" } },
    empty,
  );
  expect(g).toMatchObject({ present: true, lost: false, driver: "sim" });
});
