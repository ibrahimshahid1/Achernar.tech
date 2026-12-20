// @vitest-environment jsdom
/*
 * The capture rows of the legacy CameraControls characterization tests,
 * ported to the Capture tab (plan 8.1 rule 6). The full parity table is in
 * CameraTab.characterization.test.tsx; the rows ported here:
 *
 * | Legacy test                                                           | Status          |
 * |-----------------------------------------------------------------------|-----------------|
 * | sends the rounded current gain when the camera has a numeric gain     | kept            |
 * | leaves gain out of the capture request when there is no gain control  | kept            |
 * | sends a selection-kind gain control's rounded index as gain           | intended change: not sent |
 * | reports the applied shutter when the body could not match, + warnings | intended change: the lifecycle chip says "Applied 1/30 s (asked 0.05 s)" at ≥ 0.25 stop (plan 4.5), the Result rows replace the status line; the warnings and the re-read are kept |
 *
 * New here: S4 (a long exposure), the stream route for bodies without
 * dedicated stills, the retention copy, the session list and Sequences.
 */

import { act, cleanup, fireEvent, screen } from "@testing-library/react";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { achernarApi, commandRegistry, usesDjangoRelay, type CamFormat } from "@/api/achernar";
import type { RelayCommandResult } from "@/types/achernar";
import { CaptureTab } from "./CaptureTab";
import { captureResult, control, descriptor, drivers, liveCamera, plain } from "./testFixtures";
import { advance, button, click, enterNumber, renderWithProviders, resetStores, setStatus, stubLayoutApis } from "./testHarness";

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
  const view = renderWithProviders(<CaptureTab />);
  await advance(0);
  return view;
}

const text = (element: Element | null | undefined) => plain(element?.textContent);
const tab = () => document.querySelector<HTMLElement>('[data-slot="capture-tab"]')!;
const captureCalls = () => api.command.mock.calls
  .filter(([action]) => action === "camera.capture")
  .map(([action, payload]) => [action, payload ?? {}] as const);
const gateOf = (name: string) => text(button(name).closest('[data-slot="capability-gate"]'));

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
  api.command.mockImplementation(async (action) => (action === "camera.capture" ? ok(captureResult() as never) : ok()));
  resetStores();
  setStatus(liveCamera());
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("Capture tab characterization: capture request", () => {
  // Legacy: "sends the rounded current gain when the camera has a numeric gain control"
  it("sends the rounded current gain when the camera has a numeric gain control", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [control({ name: "gain", current: 120.6 })] }));
    await renderTab();

    await click(button("Capture"));

    expect(captureCalls()).toHaveLength(1);
    expect(captureCalls()[0][1]).toEqual({ exposure: 1, gain: 121, binning: 1, retention_policy: "retain_on_camera" });
  });

  // Legacy: "leaves gain out of the capture request when the camera has no gain control"
  it("leaves gain out of the capture request when the camera has no gain control", async () => {
    // A DSLR exposes ISO instead; a gain of 0 would override the ISO set on the body.
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      controls: [control({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200"], current: 2 })],
    }));
    await renderTab();

    await click(button("Capture"));

    const request = captureCalls()[0][1];
    expect(request.gain).toBeUndefined();
    expect(JSON.parse(JSON.stringify(request))).toEqual({ exposure: 1, binning: 1, retention_policy: "retain_on_camera" });
  });

  // Legacy: "sends a selection-kind gain control's rounded index as gain, because the check is by name only"
  it("does not send a selection-kind gain control's index as gain (intended change)", async () => {
    // CameraControls' comment said "numeric `gain` option" but checked the
    // name only, so an enumerated gain sent its index. Now only a numeric
    // gain control is sent.
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      controls: [control({ name: "gain", kind: "selection", choices: ["Low", "High"], current: 1 })],
    }));
    await renderTab();

    await click(button("Capture"));

    expect(captureCalls()[0][1].gain).toBeUndefined();
  });

  // Legacy: "reports the applied shutter when the body could not match the request, plus the daemon's warnings"
  it("reports the applied shutter when the body could not match the request, plus the daemon's warnings", async () => {
    api.command.mockImplementation(async (action) => action === "camera.capture"
      ? ok(captureResult({
        exposure: 1 / 30,
        requested_exposure: 0.05,
        exposure_error_stops: -0.58,
        shutter: "1/30",
        warnings: ["Requested 0.05 s is between shutter steps; applied 1/30."],
      }) as never)
      : ok());
    await renderTab();

    await enterNumber(screen.getByLabelText("Exposure"), "0.05");
    await click(button("Capture"));

    expect(captureCalls()[0][1].exposure).toBe(0.05);
    // Intended change: −0.58 stop is past the daemon's 0.25-stop warning
    // threshold, so the lifecycle says Applied differently (plan 4.5).
    const chip = tab().querySelector('[data-slot="command-status"]')!;
    expect(chip.getAttribute("data-state")).toBe("applied-differently");
    expect(text(chip)).toBe("Applied 1/30 s (asked 0.05 s)");
    // The status line "Saved 6000×4000 at 1/30 (asked 0.05s) → path" becomes the Result rows.
    const result = text(screen.getByLabelText("Latest capture"));
    expect(result).toContain("6000×4000");
    expect(result).toContain("Applied 1/30 s · asked 0.05 s · \u22120.58 stop");
    expect(result).toContain("missing: no sensor thermometer");
    // Kept: the daemon's warnings, now each a Caution row.
    const warnings = screen.getByRole("list", { name: "Capture warnings" });
    expect(text(warnings)).toBe("Requested 0.05 s is between shutter steps; applied 1/30.");
    expect(warnings.querySelector('[data-slot="status-chip"]')?.getAttribute("data-level")).toBe("caution");
    // Kept: the controls are re-read so they match what the capture applied.
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
  });
});

describe("Capture tab: routing and result", () => {
  it("labels a dedicated-still capture and keeps the retention note verbatim", async () => {
    await renderTab();
    expect(text(button("Capture").closest('[data-slot="command-button"]'))).toContain("RAW + JPEG + FITS bundle");
    expect(text(screen.getByRole("note", { name: "Capture retention policy" }))).toBe(
      "Keep camera originals. Capture requests retain camera originals; automatic deletion is unavailable. A persistent camera copy must be verified separately.",
    );
    expect(text(tab())).toContain("Planned — Sequences. Requires a daemon sequence API.");
  });

  it("says a dedicated still sets the body's shutter, only when the body has a settable shutter (new)", async () => {
    const note = "Capture sets the camera's shutter to the step nearest this exposure, and it stays set afterwards.";
    await renderTab();
    expect(text(tab())).not.toContain(note);
    cleanup();

    const shutter = control({ name: "shutter", kind: "selection", choices: ["bulb", "30", "1", "1/4000"], current: 2, max: 3 });
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [shutter] }));
    await renderTab();
    expect(text(tab())).toContain(note);
    cleanup();

    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [{ ...shutter, read_only: true }] }));
    await renderTab();
    expect(text(tab())).not.toContain(note);
  });

  it("starts the selected stream first on a camera without dedicated stills, and bins as the format does", async () => {
    const sensor: CamFormat = { index: 7, format: "Mono16", width: 1280, height: 960, bin: 2, framerate: -1, mode: "liveview" };
    setStatus(liveCamera({ driver_id: "zwo", name: "ASI533MM" }));
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      driver_id: "zwo",
      formats: [sensor],
      capabilities: { ...descriptor().capabilities, supports_dedicated_still: false },
    }));
    api.startCameraStream.mockResolvedValue({ status: "streaming" } as never);
    await renderTab();
    expect(text(button("Capture").closest('[data-slot="command-button"]'))).not.toContain("RAW + JPEG + FITS bundle");

    await click(button("Capture"));

    expect(api.startCameraStream).toHaveBeenCalledWith(7);
    expect(captureCalls()[0][1]).toEqual({ exposure: 1, binning: 2, retention_policy: "retain_on_camera" });
  });

  it("records each committed capture in this browser session's list, with the retention outcome and assets", async () => {
    await renderTab();
    await click(button("Capture"));

    const list = screen.getByRole("list", { name: "Captures from this browser session" });
    expect(list.children).toHaveLength(1);
    expect(text(list)).toContain("2026-11-23/cap-1");
    expect(text(tab())).toContain("The rig's archive is not browsable from here yet (planned).");
    expect(text(screen.getByRole("status", { name: "Capture retention outcome" }))).toBe(
      "Effective policy: Keep camera originals (v1). Camera copy retained. No camera-file deletion was performed. Retained by policy.",
    );
    const assets = text(screen.getByRole("table", { name: "Capture assets" }));
    expect(assets).toContain("Camera raw");
    expect(assets).toContain("image/x-canon-cr3");
    expect(assets).toContain("24.1 MB");
    expect(assets).toContain("2026-11-23/cap-1/IMG_0001.CR3");
    expect(screen.getByLabelText<HTMLInputElement>("sha256 of Camera raw").value).toMatch(/^9f2c4e1ab07d/);
  });

  it("refuses an unreadable route before sending: Not sent, never Indeterminate", async () => {
    // A camera without dedicated stills and without a stream: the capability
    // says so first; the runner's NotSentError path is covered in captureCommand.test.ts.
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      formats: [],
      capabilities: { ...descriptor().capabilities, supports_dedicated_still: false, supports_stream: false },
    }));
    await renderTab();
    expect(button("Capture")).toHaveProperty("disabled", true);
    expect(gateOf("Capture")).toContain("Not supported by this camera driver");
  });
});

describe("Capture tab: S4 long exposure", () => {
  it("recovers the one shorter frame when the relay wait ends before Abort", async () => {
    vi.mocked(usesDjangoRelay).mockReturnValue(true);
    const capture_actions = ["camera.capture_result", "camera.abort_exposure"];
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      capabilities: { ...descriptor().capabilities, supports_exposure_abort: true },
    }));
    let requestId = "";
    let released = false;
    api.command.mockImplementation(async (action, payload) => {
      if (action === "camera.capture") {
        requestId = String(payload?.client_request_id ?? "");
        return { ok: null, pending: true };
      }
      if (action === "camera.abort_exposure") {
        released = true;
        return ok({ status: "aborting", capture_id: "cap-1" });
      }
      if (action === "camera.capture_result") {
        const result = captureResult({
          shutter: "bulb", exposure: 8.54, requested_exposure: 60, aborted: true,
          warnings: ["Exposure ended early by Abort after 8.54 s of 60 s."],
        }, { client_request_id: requestId });
        return ok({
          client_request_id: requestId, capture_id: result.capture_id,
          status: released ? "committed" : "exposing",
          frame_id: released ? result.id : null, result: released ? result : null,
        });
      }
      return ok();
    });
    setStatus(liveCamera({ capture_actions }));
    await renderTab();
    await enterNumber(screen.getByLabelText("Exposure"), "60");
    await click(button("Capture"));
    expect(requestId).toMatch(/^[a-zA-Z0-9_-]{1,64}$/);
    setStatus(liveCamera({ capture_actions, exposing: true, status: "exposing",
      exposure_s: 60, exposure_abortable: true, operation_id: "cap-1" }));
    await advance(2000);
    expect(api.command).toHaveBeenCalledWith("camera.capture_result", { client_request_id: requestId });
    await click(button("Abort exposure"));
    expect(api.command).toHaveBeenCalledWith("camera.abort_exposure", { capture_id: "cap-1" });
    setStatus(liveCamera({ capture_actions }));
    await advance(2000);
    expect(captureCalls()).toHaveLength(1);
    expect(text(tab())).toContain("Verified · late");
    expect(text(screen.getByLabelText("Latest capture"))).toContain("Ended early by Abort · Applied 8.54 s · asked 60 s");
    expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
  });

  it("sends an abort for the current open bulb and keeps stream stop disabled", async () => {
    api.getCameraDescriptor.mockResolvedValue(descriptor({
      capabilities: { ...descriptor().capabilities, supports_exposure_abort: true },
    }));
    await renderTab();
    setStatus(liveCamera({ streaming: true, status: "exposing", exposing: true, progress: 0.25,
      exposure_s: 60, exposure_abortable: true, operation_id: "current", capture_actions: ["camera.abort_exposure"] }));
    await advance(0);
    expect(button("Stop live view")).toHaveProperty("disabled", true);
    expect(button("Abort exposure")).toHaveProperty("disabled", false);
    await click(button("Abort exposure"));
    expect(api.command).toHaveBeenCalledWith("camera.abort_exposure", { capture_id: "current" });
  });

  it("shows the measured duration and original request after a bulb abort", async () => {
    api.command.mockResolvedValue(ok(captureResult({
      shutter: "bulb", exposure: 5.2, requested_exposure: 60, aborted: true,
    }) as never));
    await renderTab();
    await enterNumber(screen.getByLabelText("Exposure"), "60");
    await click(button("Capture"));
    await advance(0);
    expect(text(screen.getByLabelText("Latest capture"))).toContain("Ended early by Abort · Applied 5.2 s · asked 60 s");
  });

  it("explains the timed limit on bodies without bulb", async () => {
    const shutter = control({ name: "shutter", kind: "selection", choices: ["30", "1/125"], max: 1 });
    api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [shutter] }));
    await renderTab();
    await enterNumber(screen.getByLabelText("Exposure"), "60");
    expect(text(tab())).toContain("shorten the exposure to 30 s");
  });

  it("shows the hatched estimate, and Abort exposure and Stop live view disabled with their reasons", async () => {
    let finish: (value: RelayCommandResult) => void = () => {};
    api.command.mockImplementation((action) => action === "camera.capture"
      ? new Promise<RelayCommandResult>((resolve) => { finish = resolve; })
      : Promise.resolve(ok()));
    setStatus(liveCamera({ streaming: true, status: "streaming" }));
    await renderTab();

    await enterNumber(screen.getByLabelText("Exposure"), "300");
    await click(button("Capture"));
    setStatus(liveCamera({ streaming: true, status: "exposing", exposing: true, progress: 0.3 }));
    await advance(0);

    const section = screen.getByRole("region", { name: "Exposure in progress" });
    expect(text(section)).toMatch(/Exposing · est\. 90 of 300 s · ends ≈ \d\d:\d\d:\d\d \(estimate\)/);
    const bar = screen.getByRole("progressbar", { name: "Exposure, estimated progress" });
    expect(bar.getAttribute("aria-valuenow")).toBe("30");
    // The capture's own record carries the same estimate while it waits.
    const chip = tab().querySelector('[data-slot="command-status"]')!;
    expect(text(chip)).toContain("Exposing · est. 90 of 300 s");
    expect(text(chip)).toMatch(/Working… \d\d:\d\d/);

    expect(button("Abort exposure")).toHaveProperty("disabled", true);
    expect(gateOf("Abort exposure")).toContain("Not supported by this camera driver. The exposure ends in about 3 min 30 s.");
    expect(button("Stop live view")).toHaveProperty("disabled", true);
    expect(gateOf("Stop live view")).toContain("Cannot stop during an exposure (exposure_abort_unsupported)");
    expect(button("Capture")).toHaveProperty("disabled", true);
    expect(gateOf("Capture")).toContain("Camera busy: exposure in progress");

    // Over a long exposure the estimate advances with status.
    setStatus(liveCamera({ streaming: true, status: "exposing", exposing: true, progress: 0.5 }));
    await advance(0);
    expect(text(section)).toContain("Exposing · est. 150 of 300 s");

    await act(async () => {
      finish(ok(captureResult({ exposure: 300, requested_exposure: 300 }) as never));
    });
    setStatus(liveCamera({ streaming: true, status: "streaming" }));
    await advance(0);
    expect(screen.queryByRole("region", { name: "Exposure in progress" })).toBeNull();
    expect(text(tab().querySelector('[data-slot="command-status"]'))).toBe("Applied 300 s");
  });
});

describe("Capture tab: exposure field", () => {
  it("keeps the exposure across remounts and commits only valid values", async () => {
    const view = await renderTab();
    const field = screen.getByLabelText<HTMLInputElement>("Exposure");
    await act(async () => {
      fireEvent.change(field, { target: { value: "0" } });
    });
    expect(text(tab())).toContain("Minimum is 0.001 s");
    await enterNumber(field, "2.5");
    view.unmount();
    await renderTab();
    expect(screen.getByLabelText<HTMLInputElement>("Exposure").value).toBe("2.500");
  });
});
