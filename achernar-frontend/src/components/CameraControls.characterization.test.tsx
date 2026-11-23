// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
    achernarApi,
    usesDjangoRelay,
    type CamFormat,
    type CamParam,
    type CameraDescriptor,
    type CaptureResult,
    type DiscoveryReport,
    type DriverCapabilityReport,
} from "../api/achernar";
import { getHardwareTransport } from "../lib/runtime";
import type { EquipmentState } from "../types/achernar";
import CameraControls from "./CameraControls";

/**
 * Characterization tests (plan M3, rule 8.1-6 "Parity before redirect").
 *
 * They pin down how the legacy camera panel behaves today, before the
 * Inspector's Camera and Capture tabs replace it. Each test states one
 * behaviour the replacement must keep, or carries an "Intended change"
 * comment. `useDaemonStatus` is mocked as a whole module so these tests do
 * not depend on how the status hook is implemented.
 */

type LiveCamera = NonNullable<EquipmentState["camera"]>;

const daemon = vi.hoisted(() => ({
    status: {} as {
        data: EquipmentState | undefined;
        lastKnown: EquipmentState | undefined;
        online: boolean;
        isError: boolean;
        refetch: () => Promise<unknown>;
    },
}));

vi.mock("../hooks/useDaemonStatus", () => ({
    useDaemonStatus: () => daemon.status,
}));

vi.mock("../api/achernar", () => ({
    achernarApi: {
        getDriverCapabilities: vi.fn(),
        getCameraDescriptor: vi.fn(),
        getCameraParameters: vi.fn(),
        setCameraParameter: vi.fn(),
        startCameraStream: vi.fn(),
        stopCameraStream: vi.fn(),
        capture: vi.fn(),
        connectCamera: vi.fn(),
        disconnect: vi.fn(),
        discoverDevices: vi.fn(),
    },
    usesDjangoRelay: vi.fn(() => false),
}));

vi.mock("../lib/runtime", () => ({
    getHardwareTransport: vi.fn(() => "daemon"),
    isTauriRuntime: vi.fn(() => false),
}));

const api = vi.mocked(achernarApi);
const refetch = vi.fn<() => Promise<unknown>>();

const liveviewFormat: CamFormat = {
    index: 0, format: "JPEG", width: 960, height: 640, bin: 1, framerate: 30, mode: "liveview",
};
const stillFormat: CamFormat = {
    index: 1, format: "CR3", width: 6000, height: 4000, bin: 1, framerate: 0, mode: "still",
};

function control(overrides: Partial<CamParam> & Pick<CamParam, "name">): CamParam {
    return {
        kind: "number", read_only: false, min: 0, max: 1000, step: 1, default: 0, current: 0, choices: [],
        ...overrides,
    };
}

function descriptor(overrides: Partial<CameraDescriptor> = {}): CameraDescriptor {
    return {
        connected: true,
        connection_id: "conn-1",
        name: "Canon EOS R50",
        driver_id: "gphoto2",
        device_index: 0,
        hardware_id: null,
        activity: "idle",
        streaming: false,
        active_format_index: null,
        operation_id: null,
        exposure_progress: null,
        temperature_c: null,
        cooler_on: null,
        last_error: null,
        capabilities: {
            supports_stream: true,
            supports_dedicated_still: true,
            supports_exposure_abort: false,
            supports_cooling: false,
            supports_temperature: false,
            supports_hardware_binning: false,
            supports_roi: false,
        },
        formats: [liveviewFormat, stillFormat],
        controls: [],
        latest_frame: null,
        ...overrides,
    };
}

function liveCamera(overrides: Partial<LiveCamera> = {}): LiveCamera {
    return {
        connected: true, connection_id: "conn-1", streaming: false, status: "idle", cooling: false, temperature: null,
        ...overrides,
    };
}

/** What the mocked `useDaemonStatus` returns on the next render. */
function setDaemonStatus(camera: LiveCamera | null, online = true) {
    const data: EquipmentState | undefined = online ? { connected: true, camera } : undefined;
    daemon.status = { data, lastKnown: data, online, isError: !online, refetch };
}

const drivers: DriverCapabilityReport = {
    bridge_version: "test",
    camera: [
        { id: "svb", label: "SVBony", compiled: true, enabled: true },
        { id: "zwo", label: "ZWO ASI", compiled: true, enabled: true },
    ],
    mount: [],
    focuser: [],
};

const twoCameraScan: DiscoveryReport = {
    cameras: [
        { driver_id: "zwo", driver_label: "ZWO ASI", index: 1, name: "ASI533MC Pro" },
        { driver_id: "zwo", driver_label: "ZWO ASI", index: 0, name: "ASI120MM Mini" },
    ],
    probes: [],
    scanned_at: "2026-11-23T22:00:00Z",
    notes: [],
};

function captureResult(metadata: Partial<CaptureResult["metadata"]> = {}): CaptureResult {
    return {
        capture_id: "cap-1",
        id: "frame-1",
        status: "committed",
        width: 6000,
        height: 4000,
        relative_dir: "2026-11-23/cap-1",
        assets: [],
        retention: {
            requested_policy: "retain_on_camera",
            effective_policy: "retain_on_camera",
            policy_version: 1,
            camera_copy_state: "retained",
            camera_files_deleted: false,
            deletion_eligible: false,
            reason: "Retained by policy.",
        },
        path: "2026-11-23/cap-1/IMG_0001.CR3",
        metadata: {
            exposure: 1,
            requested_exposure: 1,
            exposure_error_stops: 0,
            gain: 0,
            temperature: 0,
            temperature_state: "missing",
            timestamp: "2026-11-23T22:00:00Z",
            completed_at: "2026-11-23T22:00:01Z",
            ...metadata,
        },
    };
}

async function advance(ms: number) {
    await act(async () => {
        await vi.advanceTimersByTimeAsync(ms);
    });
}

/** Render, then let the descriptor and driver-list requests settle. */
async function renderPanel() {
    const view = render(<CameraControls />);
    await advance(0);
    return view;
}

async function click(element: HTMLElement) {
    await act(async () => {
        fireEvent.click(element);
    });
    await advance(0);
}

const statusLine = () => document.querySelector(".cam-status")?.textContent ?? "";
const formatSelect = () => document.querySelector<HTMLSelectElement>(".cam-row select.cam-select")!;
const button = (name: string) => screen.getByRole("button", { name });

beforeEach(() => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date"] });
    vi.resetAllMocks();
    vi.mocked(getHardwareTransport).mockReturnValue("daemon");
    vi.mocked(usesDjangoRelay).mockReturnValue(false);
    refetch.mockResolvedValue(undefined);
    api.getDriverCapabilities.mockResolvedValue(drivers);
    api.getCameraDescriptor.mockResolvedValue(descriptor());
    api.getCameraParameters.mockResolvedValue([]);
    setDaemonStatus(liveCamera());
});

afterEach(() => {
    cleanup();
    vi.useRealTimers();
});

describe("CameraControls characterization: capture request", () => {
    it("sends the rounded current gain when the camera has a numeric gain control", async () => {
        api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [control({ name: "gain", current: 120.6 })] }));
        api.capture.mockResolvedValue(captureResult());
        await renderPanel();

        await click(button("Capture bundle"));

        expect(api.capture).toHaveBeenCalledTimes(1);
        expect(api.capture).toHaveBeenCalledWith({
            exposure: 1, gain: 121, binning: 1, retention_policy: "retain_on_camera",
        });
    });

    it("leaves gain out of the capture request when the camera has no gain control", async () => {
        // A DSLR exposes ISO instead; a gain of 0 would override the ISO set on the body.
        api.getCameraDescriptor.mockResolvedValue(descriptor({
            controls: [control({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200"], current: 2 })],
        }));
        api.capture.mockResolvedValue(captureResult());
        await renderPanel();

        await click(button("Capture bundle"));

        const request = api.capture.mock.calls[0][0];
        // In memory the key is present with `undefined`; the JSON body both
        // transports send has no `gain` at all.
        expect(request.gain).toBeUndefined();
        expect(JSON.parse(JSON.stringify(request))).toEqual({
            exposure: 1, binning: 1, retention_policy: "retain_on_camera",
        });
    });

    it("sends a selection-kind gain control's rounded index as gain, because the check is by name only", async () => {
        // Looks like a bug: the code comment says "numeric `gain` option", but
        // the lookup ignores `kind`, so an enumerated gain sends its index.
        api.getCameraDescriptor.mockResolvedValue(descriptor({
            controls: [control({ name: "gain", kind: "selection", choices: ["Low", "High"], current: 1 })],
        }));
        api.capture.mockResolvedValue(captureResult());
        await renderPanel();

        await click(button("Capture bundle"));

        expect(api.capture.mock.calls[0][0].gain).toBe(1);
    });

    it("reports the applied shutter when the body could not match the request, plus the daemon's warnings", async () => {
        // Intended change in M4: Capture compares the applied exposure in stops
        // and reports "Applied differently" only at 0.25 stop or more (plan 4.5);
        // today any difference over 1e-6 s is reported.
        api.capture.mockResolvedValue(captureResult({
            exposure: 1 / 30,
            requested_exposure: 0.05,
            exposure_error_stops: -0.58,
            shutter: "1/30",
            warnings: ["Requested 0.05 s is between shutter steps; applied 1/30."],
        }));
        await renderPanel();

        await act(async () => {
            fireEvent.change(screen.getByRole("spinbutton"), { target: { value: "0.05" } });
        });
        await click(button("Capture bundle"));

        expect(api.capture.mock.calls[0][0].exposure).toBe(0.05);
        expect(statusLine()).toBe(
            "Saved 6000×4000 at 1/30 (asked 0.05s) → 2026-11-23/cap-1/IMG_0001.CR3 Control path: direct daemon.",
        );
        expect(screen.getByRole("list", { name: "Capture warnings" }).textContent)
            .toBe("Requested 0.05 s is between shutter steps; applied 1/30.");
        // The controls are re-read so they match what the capture applied.
        expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
    });
});

describe("CameraControls characterization: live view format", () => {
    it("selects the first live-view format and starts live view on it", async () => {
        api.getCameraDescriptor.mockResolvedValue(descriptor({ formats: [stillFormat, { ...liveviewFormat, index: 3 }] }));
        api.startCameraStream.mockResolvedValue({ status: "streaming", format: "JPEG", width: 960, height: 640 });
        await renderPanel();
        expect(formatSelect().value).toBe("3");

        await click(button("Start"));

        expect(api.startCameraStream).toHaveBeenCalledWith(3);
        expect(statusLine()).toBe("Streaming 960x640 JPEG Control path: direct daemon.");
    });

    it("blocks live view for a still format on a dedicated-still camera", async () => {
        await renderPanel();
        await act(async () => {
            fireEvent.change(formatSelect(), { target: { value: String(stillFormat.index) } });
        });

        const start = button("Start");
        expect(start).toHaveProperty("disabled", true);
        expect(start.getAttribute("title")).toBe("Dedicated still exposures use Capture bundle; select live view for preview");
        expect(screen.getByText(/Capture bundle takes one dedicated still exposure/).textContent).toContain(
            "Select a live-view format to start a preview.",
        );
        await click(start);
        expect(api.startCameraStream).not.toHaveBeenCalled();
        // startStream's own guard message, "Select a live-view format for
        // preview; dedicated still exposures use Capture bundle.", cannot be
        // reached from the DOM: the button is disabled whenever it would apply.
        expect(statusLine()).not.toContain("Select a live-view format for preview");
    });
});

describe("CameraControls characterization: descriptor", () => {
    it("retries the descriptor 750 ms after a failure, then every 1 s, and stops once one arrives", async () => {
        api.getCameraDescriptor.mockRejectedValue(new Error("Camera is busy (acquisition gate held)."));
        await renderPanel();
        expect(api.getCameraDescriptor).toHaveBeenCalledTimes(1);
        expect(statusLine()).toBe("Camera is busy (acquisition gate held). Control path: direct daemon.");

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
        expect(statusLine()).toBe("1 controls available. Control path: direct daemon.");

        await advance(10_000);
        expect(api.getCameraDescriptor).toHaveBeenCalledTimes(4);
    });

    it("discards a descriptor from a different connection_id than live status and keeps retrying", async () => {
        setDaemonStatus(liveCamera({ connection_id: "conn-2" }));
        api.getCameraDescriptor.mockResolvedValue(descriptor({
            connection_id: "conn-1", controls: [control({ name: "gain" })],
        }));
        await renderPanel();

        expect(formatSelect().options).toHaveLength(0);
        expect(screen.queryByLabelText("Gain")).toBeNull();
        // Looks like a bug: the panel shows the connected layout, but the
        // status line keeps its initial text because the discard sets none.
        expect(statusLine()).toBe("No camera connected. Control path: direct daemon.");

        api.getCameraDescriptor.mockResolvedValue(descriptor({
            connection_id: "conn-2", controls: [control({ name: "gain" })],
        }));
        await advance(750);
        expect(api.getCameraDescriptor).toHaveBeenCalledTimes(2);
        expect(screen.getByLabelText("Gain")).not.toBeNull();
        expect(statusLine()).toBe("1 controls available. Control path: direct daemon.");
    });

    it.each([
        ["offline", false, "Camera state unavailable."],
        ["online without a camera", true, "No camera connected."],
    ])("shows the status line for a daemon %s", async (_case, online, expected) => {
        setDaemonStatus(online ? liveCamera({ connected: false, connection_id: null }) : null, online);
        await renderPanel();

        expect(api.getCameraDescriptor).not.toHaveBeenCalled();
        expect(statusLine()).toBe(`${expected} Control path: direct daemon.`);
    });
});

describe("CameraControls characterization: parameter writes", () => {
    const gain = control({ name: "gain", current: 100, max: 500 });

    async function applyGain(value: string) {
        await act(async () => {
            fireEvent.change(screen.getByLabelText("Gain"), { target: { value } });
        });
        await click(button("Apply"));
    }

    const gainValue = () => document.querySelector(".cam-param .cam-param-val")?.textContent;
    const gainField = () => screen.getByLabelText<HTMLInputElement>("Gain");

    it("re-reads the camera after a refused write, shows the camera's value and the error", async () => {
        api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [gain] }));
        api.setCameraParameter.mockRejectedValue(new Error("gain 250 refused: camera busy"));
        // The body holds 120, not the 100 the descriptor last reported.
        api.getCameraParameters.mockResolvedValue([{ ...gain, current: 120 }]);
        await renderPanel();

        await applyGain("250");

        expect(api.setCameraParameter).toHaveBeenCalledWith("gain", 250);
        expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
        expect(gainValue()).toBe("120");
        expect(gainField().value).toBe("120");
        expect(statusLine()).toBe("gain 250 refused: camera busy Control path: direct daemon.");
    });

    it("keeps the refused draft in the number field when the readback is unchanged", async () => {
        // The field resyncs only when `current` changes, so the refused value
        // stays typed in (and Apply stays enabled) while the label shows 100.
        api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [gain] }));
        api.setCameraParameter.mockRejectedValue(new Error("refused"));
        api.getCameraParameters.mockResolvedValue([gain]);
        await renderPanel();

        await applyGain("250");

        expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
        expect(gainValue()).toBe("100");
        expect(gainField().value).toBe("250");
        expect(button("Apply")).toHaveProperty("disabled", false);
    });

    it("keeps the write error when the readback also fails", async () => {
        api.getCameraDescriptor.mockResolvedValue(descriptor({ controls: [gain] }));
        api.setCameraParameter.mockRejectedValue(new Error("gain refused"));
        api.getCameraParameters.mockRejectedValue(new Error("readback failed"));
        await renderPanel();

        await applyGain("250");

        expect(gainValue()).toBe("100");
        expect(statusLine()).toBe("gain refused Control path: direct daemon.");
    });

    it.each([
        ["a number, reporting the readback rather than the request", {
            // Intended change in M4: the camera.set_parameter verifier compares
            // readback with the request (±step/2) and shows "Applied
            // differently"; today only the readback is reported (plan 4.5).
            controls: [gain],
            interact: () => applyGain("250"),
            sent: ["gain", 250],
            readback: [{ ...gain, current: 248 }],
            expected: "Gain: 248 (read back from camera).",
        }],
        ["a selection, by its choice label", {
            controls: [control({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200", "400"], current: 1 })],
            interact: async () => {
                await act(async () => {
                    fireEvent.change(screen.getByLabelText("ISO"), { target: { value: "3" } });
                });
                await advance(0);
            },
            sent: ["iso", 3],
            readback: [control({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200", "400"], current: 3 })],
            expected: "ISO: 400 (read back from camera).",
        }],
        ["a bool read back on", {
            controls: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })],
            interact: () => click(screen.getByLabelText("Cooler")),
            sent: ["cooler_on", 1],
            readback: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 1 })],
            expected: "Cooler: on (read back from camera).",
        }],
        ["a bool read back off", {
            controls: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })],
            interact: () => click(screen.getByLabelText("Cooler")),
            sent: ["cooler_on", 1],
            readback: [control({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })],
            expected: "Cooler: off (read back from camera).",
        }],
    ])("reports the read-back label after a successful write: %s", async (_case, { controls, interact, sent, readback, expected }) => {
        api.getCameraDescriptor.mockResolvedValue(descriptor({ controls }));
        api.setCameraParameter.mockResolvedValue({ status: "ok", name: String(sent[0]), value: Number(sent[1]) });
        api.getCameraParameters.mockResolvedValue(readback);
        await renderPanel();

        await interact();

        expect(api.setCameraParameter).toHaveBeenCalledWith(...sent);
        expect(api.getCameraParameters).toHaveBeenCalledTimes(1);
        expect(statusLine()).toBe(`${expected} Control path: direct daemon.`);
    });

    it("never renders the keep_images control", async () => {
        api.getCameraDescriptor.mockResolvedValue(descriptor({
            controls: [gain, control({ name: "keep_images", label: "Keep images", kind: "bool", max: 1, current: 1 })],
        }));
        await renderPanel();

        expect(screen.getByLabelText("Gain")).not.toBeNull();
        expect(screen.queryByLabelText("Keep images")).toBeNull();
    });
});

describe("CameraControls characterization: scan and connect", () => {
    beforeEach(() => {
        setDaemonStatus(liveCamera({ connected: false, connection_id: null }));
        api.discoverDevices.mockResolvedValue(twoCameraScan);
        api.connectCamera.mockImplementation(async (driver) => ({ status: "connected", camera: `${driver} camera` }));
    });

    const driverSelect = () => screen.getByRole<HTMLSelectElement>("combobox");

    it.each([
        ["hides Scan for devices on the Django relay", true, "Django relay"],
        ["offers Scan for devices on the direct daemon", false, "Direct daemon"],
    ])("%s", async (_case, relay, transportLabel) => {
        vi.mocked(usesDjangoRelay).mockReturnValue(relay);
        vi.mocked(getHardwareTransport).mockReturnValue(relay ? "django" : "daemon");
        await renderPanel();

        expect(screen.queryByRole("button", { name: "Scan for devices" }) === null).toBe(relay);
        expect(document.querySelector(".cam-transport")?.textContent).toBe(transportLabel);
    });

    it("preselects the first scanned camera's driver and index, and Connect passes that index", async () => {
        await renderPanel();

        await click(button("Scan for devices"));

        expect(driverSelect().value).toBe("zwo");
        expect(statusLine()).toBe("Found 2 cameras. Select one and press Connect. Control path: direct daemon.");
        expect(screen.getByTitle(/Select ASI533MC Pro/).className).toContain("selected");

        await click(button("Connect"));

        expect(api.connectCamera).toHaveBeenCalledWith("zwo", undefined, 1);
        expect(refetch).toHaveBeenCalledTimes(1);
        expect(statusLine()).toBe("Connected: zwo camera Control path: direct daemon.");
    });

    it("connects the index of whichever scanned camera is picked", async () => {
        await renderPanel();
        await click(button("Scan for devices"));

        await click(screen.getByTitle(/Select ASI120MM Mini/));
        await click(button("Connect"));

        expect(api.connectCamera).toHaveBeenCalledWith("zwo", undefined, 0);
    });

    it("keeps the scanned index when a driver is then chosen by hand", async () => {
        // Looks like a bug: `selectedCameraIndex` is documented as 0 for a
        // hand-picked driver, but the driver select never resets it, so the
        // index of a camera on another driver is sent.
        await renderPanel();
        await click(button("Scan for devices"));

        await act(async () => {
            fireEvent.change(driverSelect(), { target: { value: "svb" } });
        });
        await click(button("Connect"));

        expect(api.connectCamera).toHaveBeenCalledWith("svb", undefined, 1);
    });
});
