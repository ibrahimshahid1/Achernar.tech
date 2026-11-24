// @vitest-environment jsdom
/*
 * The legacy CameraControls characterization tests, ported to the Camera tab
 * (plan 8.1 rule 6, "Parity before redirect"). Each test names the legacy
 * test it ports. The Capture rows live in CaptureTab.characterization.test.tsx.
 *
 * Parity with src/components/CameraControls.characterization.test.tsx (23):
 *
 * | Legacy test                                                              | Status          | Where |
 * |--------------------------------------------------------------------------|-----------------|-------|
 * | capture: sends the rounded current gain (numeric gain control)           | kept            | CaptureTab |
 * | capture: leaves gain out when the camera has no gain control             | kept            | CaptureTab |
 * | capture: sends a selection-kind gain's rounded index                     | intended change | CaptureTab: not sent |
 * | capture: reports the applied shutter and the daemon's warnings           | intended change | CaptureTab: chip at ≥ 0.25 stop, Result rows |
 * | live view: selects the first live-view format and starts on it           | kept            | here (chip replaces the status line) |
 * | live view: blocks live view for a still format on a dedicated-still body | intended change | here: option disabled with its reason; no title= |
 * | descriptor: retries 750 ms, then every 1 s, stops once one arrives       | kept            | here |
 * | descriptor: discards another connection_id's descriptor, keeps retrying  | kept + fix      | here: "Reading camera controls…", not "No camera connected." |
 * | descriptor: status line for a daemon offline                             | intended change | here: Unknown "No daemon link: hardware state unknown" |
 * | descriptor: status line online without a camera                          | kept            | here, plus [Open Equipment] |
 * | writes: re-reads after a refused write, shows the camera's value + error | kept            | here |
 * | writes: keeps the refused draft in the number field                      | intended change | here (fix): the field shows the re-read value |
 * | writes: keeps the write error when the readback also fails               | kept            | here |
 * | writes: read-back label, a number                                        | intended change | here: "Applied 248 (asked 250)" (±step/2) |
 * | writes: read-back label, a selection                                     | kept            | here: "Applied 400" |
 * | writes: read-back label, a bool read back on                             | kept            | here: "Applied on" |
 * | writes: read-back label, a bool read back off                            | intended change | here: "Applied off (asked on)" |
 * | writes: never renders keep_images                                        | kept            | here |
 * | scan/connect: hides Scan for devices on the Django relay                 | moves to M5     | Equipment |
 * | scan/connect: offers Scan for devices on the direct daemon               | moves to M5     | Equipment |
 * | scan/connect: preselects the first scanned camera; Connect passes index  | moves to M5     | Equipment |
 * | scan/connect: connects the index of whichever scanned camera is picked   | moves to M5     | Equipment |
 * | scan/connect: keeps the scanned index when a driver is chosen by hand    | moves to M5     | Equipment |
 *
 * Observe has no connect, scan or disconnect control (plan 6.1.4); one test
 * below pins that. New here: S16 (reconnect required), Reconnect, the readback
 * header and re-read rules, the busy descriptor and the gphoto2 hint.
 */

import { cleanup, screen, within } from "@testing-library/react";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { achernarApi, commandRegistry, usesDjangoRelay } from "@/api/achernar";
import { commandStore } from "@/lib/commands/lifecycle";
import type { RelayCommandResult } from "@/types/achernar";
import { CameraTab } from "./CameraTab";
import { CaptureTab } from "./CaptureTab";
import { control, daemonRefusal, descriptor, drivers, liveCamera, liveviewFormat, plain, stillFormat } from "./testFixtures";
import { advance, button, choose, click, renderWithProviders, resetStores, setStatus, stubLayoutApis } from "./testHarness";
import { act, fireEvent } from "@testing-library/react";

vi.mock("@/api/achernar", () => ({
  achernarApi: {
    getCameraDescriptor: vi.fn(),
    getCameraParameters: vi.fn(),
    getDriverCapabilities: vi.fn(),
    command: vi.fn(),
    startCameraStream: vi.fn(),
    getStatus: vi.fn(),
  },
  usesDjangoRelay: vi.fn(() => false),
  commandRegistry: vi.fn(),
}));

vi.mock("@/lib/runtime", () => ({
  getHardwareTransport: vi.fn(() => "daemon"),
  isTauriRuntime: vi.fn(() => false),
}));

const api = vi.mocked(achernarApi);
const ok = (payload: Record<string, unknown> = {}): RelayCommandResult => ({ ok: true, payload });

async function renderTab() {
  const view = renderWithProviders(<CameraTab />);
  await advance(0);
  return view;
}

const text = (element: Element | null | undefined) => plain(element?.textContent);
const tab = () => document.querySelector<HTMLElement>('[data-slot="camera-tab"]')!;
const formatTrigger = () => screen.getByRole("combobox", { name: "Format" });
const fieldOf = (name: string) => document.querySelector<HTMLElement>(`[data-slot="control-field"][data-control="${name}"]`)!;
const chipOf = (name: string) => text(fieldOf(name).querySelector('[data-slot="command-status"]'));

beforeAll(stubLayoutApis);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date"] });
  vi.setSystemTime(new Date("2026-11-23T22:00:00Z"));
  vi.resetAllMocks();
  vi.mocked(usesDjangoRelay).mockReturnValue(false);
  vi.mocked(commandRegistry).mockResolvedValue(null as never);
  api.getDriverCapabilities.mockResolvedValue(drivers);
  api.getCameraDescriptor.mockResolvedValue(descriptor());
  api.getCameraParameters.mockResolvedValue([]);
  api.command.mockResolvedValue(ok());
  resetStores();
  setStatus(liveCamera());
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("Camera tab characterization: live view format", () => {
  // Legacy: "selects the first live-view format and starts live view on it"
  it("selects the first live-view format and starts live view on it", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ formats: [stillFormat, { ...liveviewFormat, index: 3 }] }));
    api.command.mockImplementation(async (action) =>
      action === "camera.start_stream" ? ok({ status: "streaming", format: "JPEG", width: 960, height: 640 }) : ok());
    await renderTab();
    expect(text(formatTrigger())).toContain("JPEG · 960×640 · bin1 · live view · preview cap 30 fps");

    await click(button("Start live view"));
    expect(api.command).toHaveBeenCalledWith("camera.start_stream", { format_index: 3 });

    // Intended change: the status line "Streaming 960x640 JPEG" becomes the
    // lifecycle chip, verified from fresh status (stage 1; no viewer mounted).
    setStatus(liveCamera({ streaming: true, status: "streaming" }));
    await advance(300);
    expect(text(tab().querySelector('[data-slot="command-status"]'))).toBe("Live view on");
    expect(button("Stop live view")).not.toBeNull();
    expect(formatTrigger()).toHaveProperty("disabled", true);
    expect(text(tab())).toContain("Stop live view to change format");
  });

  // Legacy: "blocks live view for a still format on a dedicated-still camera"
  it("blocks live view for a still format on a dedicated-still camera", async () => {
    await renderTab();

    // Intended change: the still format cannot be chosen at all; its option
    // says why. CameraControls let it be selected, then disabled Start with a
    // title= tooltip.
    await click(formatTrigger());
    const still = screen.getByRole("option", { name: /CR3/ });
    expect(still.getAttribute("aria-disabled")).toBe("true");
    expect(text(still)).toContain("Still only: one shutter actuation per frame");
    await act(async () => {
      fireEvent.keyDown(still, { key: "Escape" });
    });
    await advance(0);

    // Only still formats: Start is disabled with the plan's visible reason, never sends.
    cleanup();
    api.getCameraDescriptor.mockResolvedValue(descriptor({ formats: [stillFormat] }));
    await renderTab();
    const start = button("Start live view");
    expect(start).toHaveProperty("disabled", true);
    expect(text(start.closest('[data-slot="capability-gate"]'))).toContain(
      "This format fires the shutter for every frame. Choose a live-view format.",
    );
    expect(document.querySelector("[title]")).toBeNull();
    await click(start);
    expect(api.command).not.toHaveBeenCalledWith("camera.start_stream", expect.anything());
  });

  it("keeps the gphoto2 live-view speed hint verbatim, for gphoto2 only", async () => {
    await renderTab();
    expect(text(tab())).toContain(
      "Live-view speed depends on camera shutter and lighting. A long shutter can slow the preview; try a shorter shutter for smoother framing, then restore your exposure settings before capture.",
    );
    cleanup();
    setStatus(liveCamera({ driver_id: "zwo" }));
    api.getCameraDescriptor.mockResolvedValue(descriptor({ driver_id: "zwo" }));
    await renderTab();
    expect(text(tab())).not.toContain("Live-view speed depends");
  });
});

describe("Camera tab characterization: descriptor", () => {
  // Legacy: "retries the descriptor 750 ms after a failure, then every 1 s, and stops once one arrives"
  it("retries the descriptor 750 ms after a failure, then every 1 s, and stops once one arrives", async () => {
    api.getCameraDescriptor.mockRejectedValue(new Error("Camera is busy (acquisition gate held)."));
    await renderTab();
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(1);
    expect(text(tab())).toContain("Camera is busy (acquisition gate held).");

    await advance(749);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(1);
    await advance(1);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(2);
    await advance(999);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(2);
    await advance(1);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(3);

    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [control({ name: "gain" })] }));
    await advance(1000);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(4);
    // react-query publishes the result one scheduler tick later.
    await advance(1);
    // "1 controls available." becomes the controls themselves.
    expect(screen.getByLabelText("Gain")).not.toBeNull();

    await advance(10_000);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(4);
  });

  it("shows a 409 camera_busy descriptor as Controls busy: camera in use, on the same cadence", async () => {
    api.getCameraDescriptor.mockRejectedValue(daemonRefusal(409, "camera_busy", "camera busy"));
    await renderTab();
    expect(text(tab())).toContain("Controls busy: camera in use");
    await advance(750);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(2);
  });

  // Legacy: "discards a descriptor from a different connection_id than live status and keeps retrying"
  it("discards a descriptor from a different connection_id than live status and keeps retrying", async () => {
    setStatus(liveCamera({ connection_id: "conn-2" }));
    api.getCameraDescriptor.mockResolvedValue(descriptor({ connection_id: "conn-1", controls: [control({ name: "gain" })] }));
    await renderTab();

    expect(screen.queryByRole("combobox", { name: "Format" })).toBeNull();
    expect(screen.queryByLabelText("Gain")).toBeNull();
    // Fixed: CameraControls kept "No camera connected." here.
    expect(text(tab())).toContain("Reading camera controls…");
    expect(text(tab())).not.toContain("No camera connected.");

    api.getCameraDescriptor.mockResolvedValue(descriptor({ connection_id: "conn-2", controls: [control({ name: "gain" })] }));
    await advance(750);
    expect(api.getCameraDescriptor).toHaveBeenCalledTimes(2);
    await advance(1);
    expect(screen.getByLabelText("Gain")).not.toBeNull();
  });

  // Legacy: "shows the status line for a daemon offline" / "… online without a camera"
  it.each([
    ["offline", false, "No daemon link: hardware state unknown"],
    ["online without a camera", true, "No camera connected."],
  ])("shows the empty state for a daemon %s", async (_case, online, expected) => {
    setStatus(online ? liveCamera({ connected: false, connection_id: null }) : null, online);
    await renderTab();

    expect(api.getCameraDescriptor).not.toHaveBeenCalled();
    expect(text(tab())).toContain(expected);
    const equipment = screen.queryByRole("link", { name: "Open Equipment" });
    expect(equipment === null).toBe(!online);
    if (equipment) expect(equipment.getAttribute("href")).toBe("/equipment");
  });

  it("offers no connect, scan or disconnect control in Observe (they move to Equipment, M5)", async () => {
    setStatus(liveCamera({ connected: false, connection_id: null }));
    await renderTab();
    expect(screen.queryByRole("button", { name: /connect|scan/i })).toBeNull();
    cleanup();
    setStatus(liveCamera());
    await renderTab();
    expect(screen.queryByRole("button", { name: /disconnect|scan|^connect/i })).toBeNull();
  });
});

describe("Camera tab characterization: parameter writes", () => {
  const gain = control({ name: "gain", current: 100, max: 500 });

  async function applyGain(value: string) {
    await act(async () => {
      fireEvent.change(screen.getByLabelText("Gain"), { target: { value } });
    });
    await click(button("Apply"));
  }

  const gainField = () => screen.getByLabelText<HTMLInputElement>("Gain");

  // Legacy: "re-reads the camera after a refused write, shows the camera's value and the error"
  it("re-reads the camera after a refused write, shows the camera's value and the error", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [gain] }));
    api.command.mockRejectedValue(daemonRefusal(409, "camera_busy", "gain 250 refused: camera busy"));
    // The body holds 120, not the 100 the descriptor last reported.
    api.getCameraParameters.mockResolvedValue([{ ...gain, current: 120 }]);
    await renderTab();

    await applyGain("250");

    expect(api.command).toHaveBeenCalledWith("camera.set_parameter", { name: "gain", value: 250 });
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
    expect(gainField().value).toBe("120");
    expect(chipOf("gain")).toContain("Rejected: camera_busy");
    expect(chipOf("gain")).toContain("Camera busy with another operation");
    expect(chipOf("gain")).toContain("gain 250 refused: camera busy");
  });

  // Legacy: "keeps the refused draft in the number field when the readback is unchanged"
  it("shows the camera's value, not the refused draft, when the readback is unchanged", async () => {
    // Intended change (a fix): CameraControls kept 250 typed in, with Apply
    // enabled, while its label said 100.
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [gain] }));
    api.command.mockRejectedValue(daemonRefusal(409, "camera_busy", "refused"));
    api.getCameraParameters.mockResolvedValue([gain]);
    await renderTab();

    await applyGain("250");

    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
    expect(gainField().value).toBe("100");
  });

  // Legacy: "keeps the write error when the readback also fails"
  it("keeps the write error when the readback also fails", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [gain] }));
    api.command.mockRejectedValue(daemonRefusal(409, "camera_busy", "gain refused"));
    api.getCameraParameters.mockRejectedValue(new Error("readback failed"));
    await renderTab();

    await applyGain("250");

    expect(gainField().value).toBe("100");
    expect(chipOf("gain")).toContain("gain refused");
    expect(text(tab())).toContain("readback failed");
  });

  // Legacy: "reports the read-back label after a successful write: …" (four cases)
  it.each([
    ["a number, read back differently", {
      // Intended change: CameraControls reported the readback alone; the
      // verifier compares it with the request within ±step/2 (plan 4.5).
      controls: [gain],
      interact: () => applyGain("250"),
      sent: ["gain", 250],
      readback: [{ ...gain, current: 248 }],
      expected: "Applied 248 (asked 250)",
      level: "caution",
    }],
    ["a selection, by its choice label", {
      controls: [control({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200", "400"], current: 1 })],
      interact: () => choose(screen.getByLabelText("ISO"), "400"),
      sent: ["iso", 3],
      readback: [control({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200", "400"], current: 3 })],
      expected: "Applied 400",
      level: "normal",
    }],
    ["a bool read back on", {
      controls: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })],
      interact: () => click(screen.getByLabelText("Cooler")),
      sent: ["cooler_on", 1],
      readback: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 1 })],
      expected: "Applied on",
      level: "normal",
    }],
    ["a bool read back off", {
      // Intended change: "Cooler: off (read back from camera)." is now the
      // mismatch it is.
      controls: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })],
      interact: () => click(screen.getByLabelText("Cooler")),
      sent: ["cooler_on", 1],
      readback: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })],
      expected: "Applied off (asked on)",
      level: "caution",
    }],
  ])("reports the read-back after a successful write: %s", async (_case, { controls, interact, sent, readback, expected, level }) => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls }));
    // The daemon's reply (api/camera.rs set_parameter): the request, and the
    // camera's own readback as `value` and `applied_value`.
    const applied = readback[0].current;
    api.command.mockResolvedValue(ok({ status: "ok", name: sent[0], requested_value: sent[1], value: applied, applied_value: applied }));
    api.getCameraParameters.mockResolvedValue(readback);
    await renderTab();

    await interact();
    await advance(0);

    expect(api.command).toHaveBeenCalledWith("camera.set_parameter", { name: sent[0], value: sent[1] });
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
    const name = String(sent[0]);
    expect(chipOf(name)).toBe(expected);
    expect(fieldOf(name).querySelector('[data-slot="status-chip"]')?.getAttribute("data-level")).toBe(level);
  });

  // Legacy: "never renders the keep_images control"
  it("never renders the keep_images control", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      controls: [gain, control({ name: "keep_images", label: "Keep images", kind: "bool", max: 1, current: 1 })],
    }));
    await renderTab();

    expect(screen.getByLabelText("Gain")).not.toBeNull();
    expect(screen.queryByLabelText("Keep images")).toBeNull();
  });

  it("groups controls in plan order, with Advanced collapsed", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      controls: [
        control({ name: "usb_limit", label: "USB limit", group: "advanced" }),
        control({ name: "offset", label: "Offset", group: "image" }),
        control({ name: "gain", label: "Gain", group: "acquisition" }),
      ],
    }));
    await renderTab();
    const titles = [...tab().querySelectorAll('[data-slot="pane"] h4')].map((h) => h.textContent);
    expect(titles).toEqual(["Acquisition", "Image", "Advanced"]);
    const advancedBody = () => screen.getByLabelText("USB limit").closest('[data-slot="pane-body"]')!;
    expect(advancedBody().hasAttribute("hidden")).toBe(true);
    expect(screen.getByLabelText("Offset").closest('[data-slot="pane-body"]')!.hasAttribute("hidden")).toBe(false);
    await click(screen.getByRole("button", { name: "Advanced" }));
    expect(advancedBody().hasAttribute("hidden")).toBe(false);
  });
});

describe("Camera tab: readback", () => {
  it("says how long ago the controls were read, and re-reads on request", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [control({ name: "gain" })] }));
    await renderTab();
    await advance(12_000);
    expect(text(tab().querySelector('[data-slot="readback"]'))).toContain("Read from camera 12 s ago");
    await click(button("Re-read"));
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
    await advance(1000);
    expect(text(tab().querySelector('[data-slot="readback"]'))).toContain("Read from camera 1 s ago");
  });

  it("re-reads when the page becomes visible again, never during an exposure", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [control({ name: "gain" })] }));
    await renderTab();
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await advance(0);
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);

    setStatus(liveCamera({ status: "exposing", exposing: true }));
    await advance(0);
    const reread = button("Re-read");
    expect(reread).toHaveProperty("disabled", true);
    expect(text(reread.closest('[data-slot="capability-gate"]'))).toContain("Not re-read during an exposure");
    await act(async () => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await advance(0);
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
  });
});

describe("Camera tab: header", () => {
  it("shows the name, driver label and index, short connection id and the chips", async () => {
    setStatus(liveCamera({ connection_id: "3f2a9c1e-7b44-4c1d-9e0a-5d6c7b8a9f01", driver_id: "sim", name: "Simulator camera" }));
    api.getCameraDescriptor.mockResolvedValue(descriptor({ connection_id: "3f2a9c1e-7b44-4c1d-9e0a-5d6c7b8a9f01", driver_id: "sim" }));
    await renderTab();
    const header = text(tab());
    expect(header).toContain("Simulator camera");
    expect(header).toContain("Simulator · #0");
    expect(header).toContain("Connected");
    expect(header).toContain("Idle");
    // Insecure context in jsdom (no clipboard): the full id, selectable, with the reason.
    expect(screen.getByLabelText<HTMLInputElement>("Connection id").value).toBe("3f2a9c1e-7b44-4c1d-9e0a-5d6c7b8a9f01");
    expect(header).toContain("Copy unavailable here: select the text");
    const chips = [...tab().querySelectorAll('[data-slot="status-chip"]')].map((c) => [c.getAttribute("data-level"), text(c)]);
    expect(chips).toContainEqual(["caution", "Simulator"]);
  });
});

describe("Camera tab: S16 reconnect required", () => {
  it("shows Serious reconnect required with last_error and disables Start and Capture with that reason", async () => {
    setStatus(liveCamera({ status: "error", last_error: "Stream ended unexpectedly" }));
    api.getCameraDescriptor.mockResolvedValue(descriptor({ activity: "error", last_error: "Stream ended unexpectedly" }));
    renderWithProviders(<><CameraTab /><CaptureTab /></>);
    await advance(0);

    const banner = [...document.querySelectorAll('[data-slot="status-chip"][data-variant="banner"]')];
    expect(banner).toHaveLength(1);
    expect(banner[0].getAttribute("data-level")).toBe("serious");
    expect(text(banner[0])).toBe("Stream state uncertain: reconnect required · Stream ended unexpectedly");
    expect(button("Reconnect")).toHaveProperty("disabled", false);

    for (const name of ["Start live view", "Capture"]) {
      const control = button(name);
      expect(control).toHaveProperty("disabled", true);
      expect(text(control.closest('[data-slot="capability-gate"]'))).toContain("Stream state uncertain: reconnect required");
    }
  });

  it("shows a forced start's 409 camera_reconnect_required as Rejected with the plain-language line", async () => {
    api.command.mockRejectedValue(daemonRefusal(409, "camera_reconnect_required", "camera stream state is uncertain; reconnect the camera"));
    await renderTab();

    await click(button("Start live view"));
    await advance(0);

    const chip = tab().querySelector('[data-slot="command-status"]')!;
    expect(chip.getAttribute("data-state")).toBe("rejected");
    expect(text(chip.querySelector('[data-slot="status-chip"]'))).toBe("Rejected: camera_reconnect_required");
    expect(text(chip.querySelector('[data-slot="command-plain"]'))).toBe("Stream state uncertain: reconnect the camera");
    expect(text(chip.querySelector('[data-slot="command-detail"]'))).toBe("camera stream state is uncertain; reconnect the camera");
    // The refusal holds until a new connection_id appears.
    expect(text(tab())).toContain("Stream state uncertain: reconnect required");
    expect(button("Start live view")).toHaveProperty("disabled", true);
  });

  it("Reconnect disconnects, then connects with the same driver and index once status shows the camera gone", async () => {
    setStatus(liveCamera({ status: "error", last_error: "Stream ended unexpectedly", device_index: 1 }));
    api.getCameraDescriptor.mockResolvedValue(descriptor({ activity: "error", device_index: 1 }));
    await renderTab();

    await click(button("Reconnect"));
    expect(api.command).toHaveBeenCalledWith("equipment.disconnect", { equipment_type: "camera" });
    expect(api.command).not.toHaveBeenCalledWith("equipment.connect", expect.anything());

    setStatus(liveCamera({ connected: false, connection_id: null, status: "disconnected" }));
    await advance(300);
    expect(api.command).toHaveBeenCalledWith("equipment.connect", { equipment_type: "camera", driver: "gphoto2", index: 1 });
    // Between the two halves the tab shows the empty state, with the reconnect's record.
    expect(text(tab())).toContain("No camera connected.");
    const pending = tab().querySelector('[data-slot="command-status"]')!;
    expect(pending.getAttribute("data-state")).toBe("accepted");
    expect(text(pending)).toContain("Working…");

    const states = Object.values(commandStore.getState().records).map((r) => [r.action, r.state]);
    expect(states).toContainEqual(["equipment.disconnect", "verified"]);
  });
});

describe("Camera tab: lifecycle wording", () => {
  it("shows Working… with the elapsed time while a write is in flight", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [control({ name: "gain", current: 100 })] }));
    api.command.mockReturnValue(new Promise(() => {}));
    await renderTab();
    await act(async () => {
      fireEvent.change(screen.getByLabelText("Gain"), { target: { value: "200" } });
    });
    await click(button("Apply"));
    await advance(12_000);
    const chip = within(fieldOf("gain")).getByText(/Working…/);
    expect(plain(chip.textContent)).toBe("Working… 00:12");
    expect(chipOf("gain")).toContain("Requested Gain 200…");
    expect(screen.getByLabelText("Gain")).toHaveProperty("disabled", true);
  });
});
