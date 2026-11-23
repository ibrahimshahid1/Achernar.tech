// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { achernarApi } from "../api/achernar";
import { env } from "../env";
import { getHardwareTransport } from "../lib/runtime";
import MjpegLiveView from "./MjpegLiveView";

/**
 * Characterization tests (plan M3, rule 8.1-6 "Parity before redirect").
 *
 * They pin down how the legacy live preview behaves today, before
 * `previewService` replaces it. Each test states one behaviour the
 * replacement must keep, or carries an "Intended change" comment naming the
 * milestone that changes it on purpose. They run against the unmodified
 * component with the API, the environment and the WebSocket mocked.
 */

vi.mock("../api/achernar", () => ({
    achernarApi: {
        cameraSnapshot: vi.fn(),
        startCameraStream: vi.fn(),
    },
    usesDjangoRelay: vi.fn(() => false),
}));

vi.mock("../env", () => ({
    env: {
        daemonApiBase: "http://localhost:3030/api/v1",
        daemonWsUrl: "ws://localhost:3030/ws/telemetry",
        cloudApiBase: "http://localhost:8000/api",
        cloudWsUrl: "ws://localhost:8000/ws",
        enableBrowserDirectDaemon: false,
        cameraPreviewWs: "",
    },
}));

vi.mock("../lib/runtime", () => ({
    getHardwareTransport: vi.fn(() => "daemon"),
    isTauriRuntime: vi.fn(() => false),
}));

type Snapshot = Awaited<ReturnType<typeof achernarApi.cameraSnapshot>>;

/** The socket the component opens; tests drive its events by hand. */
class FakeWebSocket {
    static instances: FakeWebSocket[] = [];
    readonly url: string;
    binaryType = "blob";
    onopen: ((event: Event) => void) | null = null;
    onerror: ((event: Event) => void) | null = null;
    onclose: ((event: Event) => void) | null = null;
    onmessage: ((event: { data: unknown }) => void) | null = null;
    close = vi.fn();

    constructor(url: string) {
        this.url = url;
        FakeWebSocket.instances.push(this);
    }

    open() {
        act(() => this.onopen?.(new Event("open")));
    }

    fail() {
        act(() => this.onerror?.(new Event("error")));
    }

    drop() {
        act(() => this.onclose?.(new Event("close")));
    }

    deliver(packet: ArrayBuffer) {
        act(() => this.onmessage?.({ data: packet }));
    }
}

const DAEMON_PREVIEW_WS = "ws://localhost:3030/api/v1/camera/stream";
const WALL_START = Date.UTC(2026, 10, 23, 22, 0, 0);

const snapshotMock = () => vi.mocked(achernarApi.cameraSnapshot);
const startStreamMock = () => vi.mocked(achernarApi.startCameraStream);
const sockets = () => FakeWebSocket.instances;

let createObjectURL: ReturnType<typeof vi.fn<(blob: Blob) => string>>;
let revokeObjectURL: ReturnType<typeof vi.fn<(url: string) => void>>;
const originalCreateObjectURL = URL.createObjectURL;
const originalRevokeObjectURL = URL.revokeObjectURL;

/** Daemon packet: width u32, height u32, timestamp_ms u64, format u32 (1 = JPEG), JPEG; little-endian. */
function framePacket(timestampMs: number, { width = 960, height = 640, format = 1 } = {}): ArrayBuffer {
    const jpeg = [0xff, 0xd8, 0xff, 0xd9];
    const packet = new ArrayBuffer(20 + jpeg.length);
    const header = new DataView(packet);
    header.setUint32(0, width, true);
    header.setUint32(4, height, true);
    header.setBigUint64(8, BigInt(timestampMs), true);
    header.setUint32(16, format, true);
    new Uint8Array(packet, 20).set(jpeg);
    return packet;
}

/** A relayed snapshot; `timestamp` is in seconds, as the daemon sends it. */
function snapshot(timestampMs: number | undefined, frameCounter?: number): Snapshot {
    return {
        status: "ok",
        format: "JPEG",
        mime_type: "image/jpeg",
        width: 640,
        height: 480,
        frame_counter: frameCounter,
        timestamp: timestampMs === undefined ? undefined : timestampMs / 1000,
        data_base64: window.btoa("\xff\xd8\xff\xd9"),
    };
}

const noFrameYet: Snapshot = { status: "ok", format: "JPEG", width: 0, height: 0, data_base64: "" };

function deferred<T>() {
    let resolve!: (value: T) => void;
    let reject!: (reason: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

async function advance(ms: number) {
    await act(async () => {
        await vi.advanceTimersByTimeAsync(ms);
    });
}

function renderLive(cameraConnectionId: string | null = "conn-1") {
    return render(<MjpegLiveView cameraConnected cameraConnectionId={cameraConnectionId} />);
}

/** Relay browser: Django transport and a daemon that is not on this machine, so no preview socket. */
function useRelayTransport() {
    vi.mocked(getHardwareTransport).mockReturnValue("django");
    env.daemonApiBase = "http://rig.example:3030/api/v1";
}

const liveImage = () => screen.queryByAltText("Live camera stream");
const footer = () => document.querySelector(".liveview-status")?.textContent;
const actionButton = () => screen.getByRole("button", { name: /^(Start|Retry)$/ });

beforeEach(() => {
    vi.useFakeTimers({
        toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date", "performance"],
    });
    vi.setSystemTime(WALL_START);
    vi.resetAllMocks();
    vi.mocked(getHardwareTransport).mockReturnValue("daemon");
    env.daemonApiBase = "http://localhost:3030/api/v1";
    env.enableBrowserDirectDaemon = false;
    env.cameraPreviewWs = "";
    snapshotMock().mockResolvedValue(noFrameYet);
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
    let objectUrls = 0;
    createObjectURL = vi.fn<(blob: Blob) => string>(() => `blob:frame-${++objectUrls}`);
    revokeObjectURL = vi.fn<(url: string) => void>();
    URL.createObjectURL = createObjectURL;
    URL.revokeObjectURL = revokeObjectURL;
});

afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    URL.createObjectURL = originalCreateObjectURL;
    URL.revokeObjectURL = originalRevokeObjectURL;
});

describe("MjpegLiveView characterization: transport selection and fallback", () => {
    it("shows 'No camera connected.' and opens no preview transport without a camera", async () => {
        render(<MjpegLiveView cameraConnected={false} cameraConnectionId={null} />);
        await advance(10_000);

        expect(footer()).toBe("No camera connected.");
        expect(sockets()).toHaveLength(0);
        expect(snapshotMock()).not.toHaveBeenCalled();
        expect(actionButton()).toHaveProperty("disabled", true);
    });

    it("opens the daemon's /camera/stream WebSocket for binary frames on the direct transport", () => {
        renderLive();

        expect(sockets()).toHaveLength(1);
        expect(sockets()[0].url).toBe(DAEMON_PREVIEW_WS);
        expect(sockets()[0].binaryType).toBe("arraybuffer");
        expect(footer()).toBe("Connecting to daemon preview...");

        sockets()[0].open();
        expect(footer()).toBe("Waiting for camera frames.");
    });

    it("polls relayed snapshots at once, with no WebSocket, when the daemon is not on this machine", async () => {
        useRelayTransport();
        snapshotMock().mockResolvedValue(snapshot(Date.now(), 1));
        renderLive();
        await advance(0);

        expect(sockets()).toHaveLength(0);
        expect(snapshotMock()).toHaveBeenCalledTimes(1);
        expect(liveImage()?.getAttribute("src")).toBe("blob:frame-1");
        expect(createObjectURL.mock.calls[0][0].type).toBe("image/jpeg");
        expect(footer()).toBe("640 x 480 · 0.0 fresh fps · relay");
    });

    it("falls back to snapshot polling when the WebSocket has not opened after 3 s", async () => {
        snapshotMock().mockImplementation(async () => snapshot(Date.now(), 1));
        renderLive();
        const socket = sockets()[0];

        await advance(2999);
        expect(snapshotMock()).not.toHaveBeenCalled();
        expect(socket.close).not.toHaveBeenCalled();

        await advance(1);
        expect(socket.close).toHaveBeenCalledTimes(1);
        expect(snapshotMock()).toHaveBeenCalledTimes(1);
        // A direct-daemon fallback is labelled "snapshot"; the relay path says "relay".
        expect(footer()).toBe("640 x 480 · 0.0 fresh fps · snapshot");
    });

    it("never opens a second WebSocket after falling back, and ignores the abandoned socket", async () => {
        // Intended change in M4: previewService retries its WebSocket with
        // backoff instead of staying on snapshots for the rest of the mount.
        renderLive();
        const socket = sockets()[0];
        await advance(3000);
        expect(snapshotMock()).toHaveBeenCalledTimes(1);

        // Late events from the abandoned socket change nothing.
        socket.open();
        socket.deliver(framePacket(Date.now()));
        socket.fail();
        socket.drop();
        expect(footer()).toBe("Waiting for relayed preview frames.");
        expect(liveImage()).toBeNull();

        await advance(60_000);
        expect(sockets()).toHaveLength(1);
        // One poll chain only: 3000, 3750, ..., 63000 ms.
        expect(snapshotMock()).toHaveBeenCalledTimes(81);
    });

    it.each([
        ["errors before opening", (socket: FakeWebSocket) => socket.fail()],
        ["closes before opening", (socket: FakeWebSocket) => socket.drop()],
        ["closes after opening", (socket: FakeWebSocket) => { socket.open(); socket.drop(); }],
    ])("falls back to snapshots at once when the WebSocket %s", async (_case, event) => {
        renderLive();
        const socket = sockets()[0];
        await advance(100);

        event(socket);
        await advance(0);
        expect(snapshotMock()).toHaveBeenCalledTimes(1);
        expect(socket.close).toHaveBeenCalled();
        expect(footer()).toBe("Waiting for relayed preview frames.");

        // The 3 s connection timer does not start a second poll chain.
        await advance(3000);
        expect(snapshotMock()).toHaveBeenCalledTimes(5);
        expect(sockets()).toHaveLength(1);
    });
});

describe("MjpegLiveView characterization: snapshot polling", () => {
    it("polls every 750 ms and schedules the next poll only after a slow one settles", async () => {
        useRelayTransport();
        const first = deferred<Snapshot>();
        const second = deferred<Snapshot>();
        snapshotMock().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
        renderLive();
        expect(snapshotMock()).toHaveBeenCalledTimes(1);

        // The first request hangs for 5 s: no overlapping request is sent.
        await advance(5000);
        expect(snapshotMock()).toHaveBeenCalledTimes(1);

        await act(async () => first.resolve(noFrameYet));
        await advance(749);
        expect(snapshotMock()).toHaveBeenCalledTimes(1);
        await advance(1);
        expect(snapshotMock()).toHaveBeenCalledTimes(2);

        // A later slow request holds the cadence too.
        await advance(3000);
        expect(snapshotMock()).toHaveBeenCalledTimes(2);
        await act(async () => second.resolve(noFrameYet));
        await advance(750);
        expect(snapshotMock()).toHaveBeenCalledTimes(3);
        await advance(750);
        expect(snapshotMock()).toHaveBeenCalledTimes(4);
    });

    it("keeps polling every 750 ms after a failed request", async () => {
        useRelayTransport();
        snapshotMock().mockRejectedValueOnce(new Error("relay timeout"));
        renderLive();
        await advance(0);
        expect(footer()).toBe("Waiting for relayed preview frames.");

        await advance(750);
        expect(snapshotMock()).toHaveBeenCalledTimes(2);
    });

    it("does not re-render a relayed snapshot that repeats the last timestamp", async () => {
        useRelayTransport();
        const shownAt = Date.now();
        snapshotMock().mockResolvedValue(snapshot(shownAt, 7));
        renderLive();
        await advance(750 * 3);

        expect(snapshotMock()).toHaveBeenCalledTimes(4);
        expect(createObjectURL).toHaveBeenCalledTimes(1);
    });

    it.each([
        ["is more than 3 s old by its source timestamp", () => snapshot(Date.now() - 3001, 2)],
        // A frame counter alone is not evidence of freshness: without a source
        // timestamp the relayed frame is treated as stale.
        ["has no source timestamp", () => snapshot(undefined, 2)],
    ])("clears the preview when a relayed snapshot %s", async (_case, next) => {
        useRelayTransport();
        snapshotMock()
            .mockResolvedValueOnce(snapshot(Date.now(), 1))
            .mockImplementation(async () => next());
        renderLive();
        await advance(0);
        expect(liveImage()).not.toBeNull();

        await advance(750);
        expect(liveImage()).toBeNull();
        expect(footer()).toBe("Waiting for fresh camera frames.");
        expect(revokeObjectURL).toHaveBeenCalledWith("blob:frame-1");
    });
});

describe("MjpegLiveView characterization: WebSocket frames", () => {
    it("shows each fresh frame, revokes the previous object URL and reports fresh fps", async () => {
        renderLive();
        const socket = sockets()[0];
        socket.open();

        for (let i = 0; i < 10; i += 1) {
            socket.deliver(framePacket(Date.now()));
            await advance(100);
        }

        expect(liveImage()?.getAttribute("src")).toBe("blob:frame-10");
        expect(createObjectURL).toHaveBeenCalledTimes(10);
        expect(revokeObjectURL).toHaveBeenCalledTimes(9);
        expect(revokeObjectURL).toHaveBeenLastCalledWith("blob:frame-9");
        // Frames at 0..900 ms, measured at the 1000 ms stats tick: 9 intervals over 1 s.
        expect(footer()).toBe("960 x 640 · 9.0 fresh fps · direct preview");
    });

    it("rejects duplicate and older timestamps: they are not shown and do not count to fps", async () => {
        renderLive();
        const socket = sockets()[0];
        socket.open();
        const first = Date.now();

        socket.deliver(framePacket(first));
        await advance(100);
        socket.deliver(framePacket(first));
        await advance(100);
        socket.deliver(framePacket(first));
        await advance(100);
        socket.deliver(framePacket(first - 50));
        expect(createObjectURL).toHaveBeenCalledTimes(1);

        await advance(100);
        socket.deliver(framePacket(first + 400));
        expect(createObjectURL).toHaveBeenCalledTimes(2);

        // At the 500 ms stats tick two frames count, not five: 1 interval over 500 ms.
        await advance(100);
        expect(footer()).toBe("960 x 640 · 2.0 fresh fps · direct preview");
    });

    it("clears the image when no fresh frame has arrived for more than 3 s", async () => {
        renderLive();
        const socket = sockets()[0];
        socket.open();
        socket.deliver(framePacket(Date.now()));
        expect(liveImage()).not.toBeNull();

        // Checked on the 500 ms stats tick: still shown at exactly 3 s.
        await advance(3000);
        expect(liveImage()).not.toBeNull();

        await advance(500);
        expect(liveImage()).toBeNull();
        expect(footer()).toBe("Waiting for fresh camera frames.");
        expect(revokeObjectURL).toHaveBeenCalledWith("blob:frame-1");
    });

    it("does not keep the image alive with repeated deliveries of the same timestamp", async () => {
        renderLive();
        const socket = sockets()[0];
        socket.open();
        const shownAt = Date.now();
        socket.deliver(framePacket(shownAt));

        // Repeats stop at 2750 ms, while the source time is still fresh, so
        // only the 3 s expiry (measured from the last accepted frame) applies.
        for (let elapsed = 250; elapsed <= 2750; elapsed += 250) {
            await advance(250);
            socket.deliver(framePacket(shownAt));
        }
        expect(liveImage()).not.toBeNull();

        await advance(750);
        expect(liveImage()).toBeNull();
        expect(footer()).toBe("Waiting for fresh camera frames.");
    });

    it.each([
        ["more than 3 s old by its source timestamp", () => framePacket(Date.now() - 3001)],
        ["more than 1 s ahead of this clock", () => framePacket(Date.now() + 1001)],
        ["undecodable (format other than 1)", () => framePacket(Date.now(), { format: 2 })],
        ["undecodable (header only)", () => new ArrayBuffer(20)],
    ])("clears the preview when a WebSocket frame is %s", async (_case, packet) => {
        renderLive();
        const socket = sockets()[0];
        socket.open();
        socket.deliver(framePacket(Date.now()));
        expect(liveImage()).not.toBeNull();
        await advance(100);

        socket.deliver(packet());
        expect(liveImage()).toBeNull();
        expect(footer()).toBe("Waiting for fresh camera frames.");
        expect(revokeObjectURL).toHaveBeenCalledWith("blob:frame-1");
    });
});

describe("MjpegLiveView characterization: Start and lifecycle", () => {
    it("Start calls startCameraStream with no format and restarts the preview transport", async () => {
        renderLive();
        await advance(3000); // on snapshots now
        const pollsBefore = snapshotMock().mock.calls.length;
        startStreamMock().mockResolvedValue({ status: "streaming", format: "JPEG", width: 960, height: 640 });

        await act(async () => {
            fireEvent.click(actionButton());
        });

        expect(startStreamMock()).toHaveBeenCalledTimes(1);
        expect(startStreamMock()).toHaveBeenCalledWith();
        // The effect re-runs: the old poll chain stops and a new socket is tried.
        expect(sockets()).toHaveLength(2);
        expect(sockets()[0].close).toHaveBeenCalled();
        // "Stream started: 960 x 640 JPEG" is set, then overwritten in the
        // same commit by the restarted transport's status.
        expect(footer()).toBe("Connecting to daemon preview...");
        await advance(2999);
        expect(snapshotMock()).toHaveBeenCalledTimes(pollsBefore);
    });

    it("shows the error and a Retry label when Start fails, until the next preview status replaces it", async () => {
        renderLive();
        startStreamMock().mockRejectedValueOnce(new Error("Camera busy: exposure in progress"));

        await act(async () => {
            fireEvent.click(actionButton());
        });
        expect(footer()).toBe("Camera busy: exposure in progress");
        expect(actionButton().textContent).toBe("Retry");
        expect(sockets()).toHaveLength(1);

        startStreamMock().mockRejectedValueOnce("not an Error");
        await act(async () => {
            fireEvent.click(actionButton());
        });
        expect(startStreamMock()).toHaveBeenCalledTimes(2);
        expect(footer()).toBe("Could not start camera stream.");
        expect(actionButton().textContent).toBe("Retry");

        // The still-running 3 s socket timeout falls back and overwrites the error.
        await advance(3000);
        expect(footer()).toBe("Waiting for relayed preview frames.");
        expect(actionButton().textContent).toBe("Start");
    });

    it("tears down and reopens the preview when the camera connection id changes", async () => {
        const { rerender } = renderLive("conn-1");
        const first = sockets()[0];
        first.open();
        const shownAt = Date.now();
        first.deliver(framePacket(shownAt));
        expect(liveImage()).not.toBeNull();

        rerender(<MjpegLiveView cameraConnected cameraConnectionId="conn-2" />);
        expect(first.close).toHaveBeenCalled();
        expect(revokeObjectURL).toHaveBeenCalledWith("blob:frame-1");
        expect(liveImage()).toBeNull();
        expect(sockets()).toHaveLength(2);

        // The new connection starts a new frame tracker: an earlier source
        // timestamp than the old connection's last frame is accepted.
        const second = sockets()[1];
        second.open();
        await advance(100);
        second.deliver(framePacket(shownAt - 50));
        expect(liveImage()?.getAttribute("src")).toBe("blob:frame-2");
    });

    it("stops polling when the camera disconnects and shows 'No camera connected.'", async () => {
        useRelayTransport();
        const { rerender } = renderLive();
        await advance(1500);
        expect(snapshotMock()).toHaveBeenCalledTimes(3);

        rerender(<MjpegLiveView cameraConnected={false} cameraConnectionId={null} />);
        await advance(10_000);
        expect(snapshotMock()).toHaveBeenCalledTimes(3);
        expect(footer()).toBe("No camera connected.");
    });

    it("closes the socket and stops all timers on unmount", async () => {
        const { unmount } = renderLive();
        const socket = sockets()[0];
        unmount();

        expect(socket.close).toHaveBeenCalled();
        await advance(10_000);
        expect(snapshotMock()).not.toHaveBeenCalled();
        expect(vi.getTimerCount()).toBe(0);
    });
});
