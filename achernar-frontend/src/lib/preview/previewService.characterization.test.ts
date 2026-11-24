// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { achernarApi } from "@/api/achernar";
import { env } from "@/env";
import { getHardwareTransport } from "@/lib/runtime";
import {
  createPreviewService,
  defaultPreviewDeps,
  type DecodedImage,
  type PreviewCamera,
  type PreviewFrame,
  type PreviewService,
  type PreviewServiceState,
} from "./previewService";
import type { PreviewStats } from "./stats";

/**
 * Parity with the legacy live preview (plan 8.1 rule 6, "Parity before
 * redirect"). Each test ports one of the 26 MjpegLiveView characterization
 * tests (src/components/MjpegLiveView.characterization.test.tsx) to the
 * preview service; the legacy test name is in the comment above it. The
 * API, the environment and the WebSocket are mocked as there; the service
 * runs with its real transport wiring (defaultPreviewDeps), except that
 * decoding (createImageBitmap, absent in jsdom) and the camera source (the
 * status store) are faked.
 *
 * | Legacy behaviour                                              | New preview service                                        |
 * |---------------------------------------------------------------|------------------------------------------------------------|
 * | No camera: no socket, no snapshot poll                        | Kept                                                       |
 * | /camera/stream socket, binaryType arraybuffer, on direct      | Kept                                                       |
 * | Relay (daemon not on this machine): snapshots at once         | Kept                                                       |
 * | Socket not open after 3 s → snapshots ("snapshot" label)      | Kept                                                       |
 * | Socket never retried after a fallback                         | Intended change: retried with backoff 1, 2, 4, 8, 15 s     |
 * | Error / close (before or after open) → snapshots at once      | Kept (and the socket is then retried, as above)            |
 * | 750 ms poll, next only after the previous settles             | Kept                                                       |
 * | Failed poll keeps the 750 ms cadence                          | Kept                                                       |
 * | Repeated snapshot timestamp not re-rendered                   | Kept                                                       |
 * | Stale or untimestamped snapshot clears the frame              | Kept                                                       |
 * | Each fresh frame shown, fresh fps counted                     | Kept; frames are ImageBitmaps (closed after upload) drawn  |
 * |                                                               | by WebGL/Canvas2D, not object URLs in an <img>: intended   |
 * | Duplicate / older timestamps dropped, not counted to fps      | Kept                                                       |
 * | Frame cleared after 3 s without a fresh frame                 | Kept                                                       |
 * | Repeated deliveries do not keep a frame alive                 | Kept                                                       |
 * | Stale, early (> 1 s ahead) or undecodable frame clears        | Kept                                                       |
 * | Start: startCameraStream() with no format, restarts transport | Intended change: Start is in the Camera tab and viewport,  |
 * |                                                               | through the command runner with the selected format index; |
 * |                                                               | the service retries its socket at once when live view      |
 * |                                                               | turns on                                                   |
 * | Start failure shown in the footer with "Retry"                | Intended change: the command lifecycle shows it; the       |
 * |                                                               | preview state only describes frames                        |
 * | New connection id: teardown, new tracker                      | Kept                                                       |
 * | Camera disconnected: polling stops                            | Kept (status that is merely not fresh no longer stops it:  |
 * |                                                               | unknown is not "disconnected", an intended change)         |
 * | Unmount: socket closed, no timers left                        | Kept, one macrotask after the last subscriber leaves (so a |
 * |                                                               | StrictMode remount keeps the socket)                       |
 */

vi.mock("@/api/achernar", () => ({
  achernarApi: {
    cameraSnapshot: vi.fn(),
    startCameraStream: vi.fn(),
  },
  usesDjangoRelay: vi.fn(() => false),
}));

vi.mock("@/env", () => ({
  env: {
    daemonApiBase: "http://localhost:3030/api/v1",
    daemonWsUrl: "ws://localhost:3030/ws/telemetry",
    cloudApiBase: "http://localhost:8000/api",
    cloudWsUrl: "ws://localhost:8000/ws",
    enableBrowserDirectDaemon: false,
    cameraPreviewWs: "",
  },
}));

vi.mock("@/lib/runtime", () => ({
  getHardwareTransport: vi.fn(() => "daemon"),
  isTauriRuntime: vi.fn(() => false),
}));

type Snapshot = Awaited<ReturnType<typeof achernarApi.cameraSnapshot>>;

/** The socket the service opens; tests drive its events by hand. */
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
    this.onopen?.(new Event("open"));
  }

  fail() {
    this.onerror?.(new Event("error"));
  }

  drop() {
    this.onclose?.(new Event("close"));
  }

  deliver(packet: ArrayBuffer) {
    this.onmessage?.({ data: packet });
  }
}

const DAEMON_PREVIEW_WS = "ws://localhost:3030/api/v1/camera/stream";
const WALL_START = Date.UTC(2026, 10, 23, 22, 0, 0);

const snapshotMock = () => vi.mocked(achernarApi.cameraSnapshot);
const startStreamMock = () => vi.mocked(achernarApi.startCameraStream);
const sockets = () => FakeWebSocket.instances;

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
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

async function advance(ms: number) {
  await vi.advanceTimersByTimeAsync(ms);
}

// ── Harness ──────────────────────────────────────────────────────────────

let camera: PreviewCamera | null;
const cameraListeners = new Set<() => void>();
let decodes: Array<DecodedImage & { close: ReturnType<typeof vi.fn> }>;
let decodedMime: string[];
let stats: PreviewStats[];
let states: PreviewServiceState[];

function setCamera(next: PreviewCamera | null) {
  camera = next;
  for (const listener of [...cameraListeners]) listener();
}

function makeService(): PreviewService {
  return createPreviewService({
    ...defaultPreviewDeps(),
    decode: async (_bytes, mimeType) => {
      const image = { width: 1, height: 1, close: vi.fn() };
      decodes.push(image);
      decodedMime.push(mimeType);
      return image;
    },
    camera: {
      get: () => camera,
      subscribe: (listener) => {
        cameraListeners.add(listener);
        return () => cameraListeners.delete(listener);
      },
    },
    publishStats: (patch) => stats.push({ ...(stats.at(-1) ?? ({} as PreviewStats)), ...patch }),
    publishState: (state) => states.push(state),
  });
}

interface Viewer {
  service: PreviewService;
  frames: PreviewFrame[];
  clears: ReturnType<typeof vi.fn>;
  unsubscribe(): void;
  /** The legacy component's `<img>` was present. */
  shown(): boolean;
}

/** Mount one Observe-rate viewer on the given connection (the legacy renderLive). */
function renderLive(connectionId: string | null = "conn-1", options: { streaming?: boolean } = {}): Viewer {
  setCamera({ connected: true, connectionId, streaming: options.streaming ?? true });
  const service = makeService();
  const frames: PreviewFrame[] = [];
  const clears = vi.fn();
  const sub = service.subscribe({ rateHz: 30, onFrame: (frame) => frames.push(frame), onClear: clears });
  return { service, frames, clears, unsubscribe: sub.unsubscribe, shown: () => service.getState().frameShown };
}

/** Relay browser: Django transport and a daemon that is not on this machine, so no preview socket. */
function useRelayTransport() {
  vi.mocked(getHardwareTransport).mockReturnValue("django");
  env.daemonApiBase = "http://rig.example:3030/api/v1";
}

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
  camera = null;
  cameraListeners.clear();
  decodes = [];
  decodedMime = [];
  stats = [];
  states = [];
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("preview service parity: transport selection and fallback", () => {
  // Legacy: "shows 'No camera connected.' and opens no preview transport without a camera"
  it("opens no preview transport without a camera", async () => {
    setCamera({ connected: false, connectionId: null, streaming: false });
    const service = makeService();
    service.subscribe({ rateHz: 30 });
    await advance(10_000);

    expect(service.getState().phase).toBe("idle");
    expect(sockets()).toHaveLength(0);
    expect(snapshotMock()).not.toHaveBeenCalled();
    // Intended change: the Start button is gated by canStartLiveView ("No camera connected").
  });

  // Legacy: "opens the daemon's /camera/stream WebSocket for binary frames on the direct transport"
  it("opens the daemon's /camera/stream WebSocket for binary frames on the direct transport", () => {
    const { service } = renderLive();

    expect(sockets()).toHaveLength(1);
    expect(sockets()[0].url).toBe(DAEMON_PREVIEW_WS);
    expect(sockets()[0].binaryType).toBe("arraybuffer");
    expect(service.getState()).toMatchObject({ phase: "connecting", transport: "socket" });

    sockets()[0].open();
    expect(service.getState()).toMatchObject({ phase: "waiting", transport: "socket" });
  });

  // Legacy: "polls relayed snapshots at once, with no WebSocket, when the daemon is not on this machine"
  it("polls relayed snapshots at once, with no WebSocket, when the daemon is not on this machine", async () => {
    useRelayTransport();
    snapshotMock().mockResolvedValue(snapshot(Date.now(), 1));
    const viewer = renderLive();
    await advance(0);

    expect(sockets()).toHaveLength(0);
    expect(snapshotMock()).toHaveBeenCalledTimes(1);
    expect(viewer.frames).toHaveLength(1);
    expect(decodedMime[0]).toBe("image/jpeg");
    expect(viewer.service.getState()).toMatchObject({ phase: "live", transport: "relay", width: 640, height: 480, fps: 0 });
  });

  // Legacy: "falls back to snapshot polling when the WebSocket has not opened after 3 s"
  it("falls back to snapshot polling when the WebSocket has not opened after 3 s", async () => {
    snapshotMock().mockImplementation(async () => snapshot(Date.now(), 1));
    const viewer = renderLive();
    const socket = sockets()[0];

    await advance(2999);
    expect(snapshotMock()).not.toHaveBeenCalled();
    expect(socket.close).not.toHaveBeenCalled();

    await advance(1);
    expect(socket.close).toHaveBeenCalledTimes(1);
    expect(snapshotMock()).toHaveBeenCalledTimes(1);
    // A direct-daemon fallback is labelled "snapshot"; the relay path says "relay".
    expect(viewer.service.getState()).toMatchObject({ phase: "live", transport: "snapshot", width: 640, height: 480 });
  });

  // Legacy: "never opens a second WebSocket after falling back, and ignores the abandoned socket"
  it("retries the WebSocket with backoff after falling back, ignores the abandoned socket, and keeps one poll chain", async () => {
    // Intended change (plan M3 note): the legacy view stayed on snapshots for
    // the rest of the mount; the service retries at 1, 2, 4, 8, then 15 s.
    const viewer = renderLive();
    const socket = sockets()[0];
    await advance(3000);
    expect(snapshotMock()).toHaveBeenCalledTimes(1);

    // Late events from the abandoned socket change nothing.
    socket.open();
    socket.deliver(framePacket(Date.now()));
    socket.fail();
    socket.drop();
    await advance(0);
    expect(viewer.service.getState()).toMatchObject({ phase: "waiting", transport: "snapshot" });
    expect(viewer.shown()).toBe(false);

    await advance(60_000);
    // Retries at 4 s, 9 s, 16 s, 27 s, 45 s and 63 s; each times out after 3 s.
    expect(sockets()).toHaveLength(7);
    // One poll chain only, through every retry: 3000, 3750, ..., 63000 ms.
    expect(snapshotMock()).toHaveBeenCalledTimes(81);
  });

  // Legacy: "falls back to snapshots at once when the WebSocket %s"
  it.each([
    ["errors before opening", (socket: FakeWebSocket) => socket.fail()],
    ["closes before opening", (socket: FakeWebSocket) => socket.drop()],
    ["closes after opening", (socket: FakeWebSocket) => { socket.open(); socket.drop(); }],
  ])("falls back to snapshots at once when the WebSocket %s", async (_case, event) => {
    const viewer = renderLive();
    const socket = sockets()[0];
    await advance(100);

    event(socket);
    await advance(0);
    expect(snapshotMock()).toHaveBeenCalledTimes(1);
    expect(socket.close).toHaveBeenCalled();
    expect(viewer.service.getState()).toMatchObject({ phase: "waiting", transport: "snapshot" });

    // The 3 s connection timer does not start a second poll chain.
    await advance(3000);
    expect(snapshotMock()).toHaveBeenCalledTimes(5);
    // Intended change: one retry socket, 1 s after the failure (legacy: none).
    expect(sockets()).toHaveLength(2);
  });
});

describe("preview service parity: snapshot polling", () => {
  // Legacy: "polls every 750 ms and schedules the next poll only after a slow one settles"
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

    first.resolve(noFrameYet);
    await advance(749);
    expect(snapshotMock()).toHaveBeenCalledTimes(1);
    await advance(1);
    expect(snapshotMock()).toHaveBeenCalledTimes(2);

    // A later slow request holds the cadence too.
    await advance(3000);
    expect(snapshotMock()).toHaveBeenCalledTimes(2);
    second.resolve(noFrameYet);
    await advance(750);
    expect(snapshotMock()).toHaveBeenCalledTimes(3);
    await advance(750);
    expect(snapshotMock()).toHaveBeenCalledTimes(4);
  });

  // Legacy: "keeps polling every 750 ms after a failed request"
  it("keeps polling every 750 ms after a failed request", async () => {
    useRelayTransport();
    snapshotMock().mockRejectedValueOnce(new Error("relay timeout"));
    const viewer = renderLive();
    await advance(0);
    expect(viewer.service.getState()).toMatchObject({ phase: "waiting", transport: "relay" });

    await advance(750);
    expect(snapshotMock()).toHaveBeenCalledTimes(2);
  });

  // Legacy: "does not re-render a relayed snapshot that repeats the last timestamp"
  it("does not re-render a relayed snapshot that repeats the last timestamp", async () => {
    useRelayTransport();
    const shownAt = Date.now();
    snapshotMock().mockResolvedValue(snapshot(shownAt, 7));
    const viewer = renderLive();
    await advance(750 * 3);

    expect(snapshotMock()).toHaveBeenCalledTimes(4);
    expect(decodes).toHaveLength(1);
    expect(viewer.frames).toHaveLength(1);
  });

  // Legacy: "clears the preview when a relayed snapshot %s"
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
    const viewer = renderLive();
    await advance(0);
    expect(viewer.shown()).toBe(true);

    await advance(750);
    expect(viewer.shown()).toBe(false);
    expect(viewer.clears).toHaveBeenCalledTimes(1);
    expect(viewer.service.getState().phase).toBe("waiting");
  });
});

describe("preview service parity: WebSocket frames", () => {
  // Legacy: "shows each fresh frame, revokes the previous object URL and reports fresh fps"
  it("shows each fresh frame, closes each bitmap after upload and reports fresh fps", async () => {
    const viewer = renderLive();
    const socket = sockets()[0];
    socket.open();

    for (let i = 0; i < 10; i += 1) {
      socket.deliver(framePacket(Date.now()));
      await advance(100);
    }

    expect(viewer.frames).toHaveLength(10);
    expect(viewer.frames.every((frame) => frame.width === 960 && frame.height === 640)).toBe(true);
    // Intended change: an ImageBitmap is closed once uploaded, instead of an object URL revoked.
    expect(decodes.every((image) => image.close.mock.calls.length === 1)).toBe(true);
    // Frames at 0..900 ms, measured at 1000 ms: 9 intervals over 1 s.
    expect(viewer.service.getState()).toMatchObject({ phase: "live", transport: "socket", width: 960, height: 640 });
    expect(viewer.service.getState().fps).toBeCloseTo(9, 5);
    expect(stats.at(-1)?.fps).toBeCloseTo(9, 5);
  });

  // Legacy: "rejects duplicate and older timestamps: they are not shown and do not count to fps"
  it("rejects duplicate and older timestamps: they are not shown and do not count to fps", async () => {
    const viewer = renderLive();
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
    await advance(0);
    expect(viewer.frames).toHaveLength(1);

    await advance(100);
    socket.deliver(framePacket(first + 400));
    await advance(0);
    expect(viewer.frames).toHaveLength(2);

    // At 500 ms two frames count, not five: 1 interval over 500 ms.
    await advance(100);
    expect(viewer.service.getState().fps).toBeCloseTo(2, 5);
  });

  // Legacy: "clears the image when no fresh frame has arrived for more than 3 s"
  it("clears the frame when no fresh frame has arrived for more than 3 s", async () => {
    const viewer = renderLive();
    const socket = sockets()[0];
    socket.open();
    socket.deliver(framePacket(Date.now()));
    await advance(0);
    expect(viewer.shown()).toBe(true);

    // Checked on the 500 ms stats tick: still shown at exactly 3 s.
    await advance(3000);
    expect(viewer.shown()).toBe(true);

    await advance(500);
    expect(viewer.shown()).toBe(false);
    expect(viewer.clears).toHaveBeenCalledTimes(1);
    expect(viewer.service.getState().phase).toBe("waiting");
  });

  // Legacy: "does not keep the image alive with repeated deliveries of the same timestamp"
  it("does not keep the frame alive with repeated deliveries of the same timestamp", async () => {
    const viewer = renderLive();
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
    expect(viewer.shown()).toBe(true);

    await advance(750);
    expect(viewer.shown()).toBe(false);
    expect(viewer.service.getState().phase).toBe("waiting");
  });

  // Legacy: "clears the preview when a WebSocket frame is %s"
  it.each([
    ["more than 3 s old by its source timestamp", () => framePacket(Date.now() - 3001)],
    ["more than 1 s ahead of this clock", () => framePacket(Date.now() + 1001)],
    ["undecodable (format other than 1)", () => framePacket(Date.now(), { format: 2 })],
    ["undecodable (header only)", () => new ArrayBuffer(20)],
  ])("clears the preview when a WebSocket frame is %s", async (_case, packet) => {
    const viewer = renderLive();
    const socket = sockets()[0];
    socket.open();
    socket.deliver(framePacket(Date.now()));
    await advance(100);
    expect(viewer.shown()).toBe(true);

    socket.deliver(packet());
    expect(viewer.shown()).toBe(false);
    expect(viewer.clears).toHaveBeenCalledTimes(1);
    expect(viewer.service.getState().phase).toBe("waiting");
  });
});

describe("preview service parity: Start and lifecycle", () => {
  // Legacy: "Start calls startCameraStream with no format and restarts the preview transport"
  it("retries the socket at once when live view turns on, and the open socket stops the poll chain", async () => {
    // Intended change: Start is camera.start_stream through the command runner
    // with the selected format index (lib/camera/cameraSession startLiveView);
    // the service never calls startCameraStream. What the legacy restart was
    // for, getting the socket back, happens when status shows live view on.
    renderLive("conn-1", { streaming: false });
    await advance(3000); // on snapshots now
    expect(sockets()).toHaveLength(1);
    expect(sockets()[0].close).toHaveBeenCalled();

    setCamera({ connected: true, connectionId: "conn-1", streaming: true });
    expect(startStreamMock()).not.toHaveBeenCalled();
    expect(sockets()).toHaveLength(2);

    sockets()[1].open();
    const pollsBefore = snapshotMock().mock.calls.length;
    await advance(2999);
    expect(snapshotMock()).toHaveBeenCalledTimes(pollsBefore);
  });

  // Legacy: "shows the error and a Retry label when Start fails, until the next preview status replaces it"
  it("keeps describing the transport when a start fails: live view still off, no early socket retry", async () => {
    // Intended change: a refused or failed start is the command record's
    // (Rejected / Failed with the daemon's words, plan 4.5), shown by the
    // button that sent it. The preview state only describes frames.
    const viewer = renderLive("conn-1", { streaming: false });
    await advance(100);
    // A failed start leaves the daemon's streaming flag off: nothing changes here.
    setCamera({ connected: true, connectionId: "conn-1", streaming: false });
    expect(sockets()).toHaveLength(1);

    // The still-running 3 s socket timeout falls back as before.
    await advance(2900);
    expect(viewer.service.getState()).toMatchObject({ phase: "waiting", transport: "snapshot" });
  });

  // Legacy: "tears down and reopens the preview when the camera connection id changes"
  it("tears down and reopens the preview when the camera connection id changes", async () => {
    const viewer = renderLive("conn-1");
    const first = sockets()[0];
    first.open();
    const shownAt = Date.now();
    first.deliver(framePacket(shownAt));
    await advance(0);
    expect(viewer.shown()).toBe(true);

    setCamera({ connected: true, connectionId: "conn-2", streaming: true });
    expect(first.close).toHaveBeenCalled();
    expect(viewer.clears).toHaveBeenCalledTimes(1);
    expect(viewer.shown()).toBe(false);
    expect(sockets()).toHaveLength(2);
    expect(viewer.service.getState().connectionId).toBe("conn-2");

    // The new connection starts a new frame tracker: an earlier source
    // timestamp than the old connection's last frame is accepted.
    const second = sockets()[1];
    second.open();
    await advance(100);
    second.deliver(framePacket(shownAt - 50));
    await advance(0);
    expect(viewer.frames).toHaveLength(2);
    expect(viewer.shown()).toBe(true);
  });

  // Legacy: "stops polling when the camera disconnects and shows 'No camera connected.'"
  it("stops polling when the camera disconnects", async () => {
    useRelayTransport();
    const viewer = renderLive();
    await advance(1500);
    expect(snapshotMock()).toHaveBeenCalledTimes(3);

    setCamera({ connected: false, connectionId: null, streaming: false });
    await advance(10_000);
    expect(snapshotMock()).toHaveBeenCalledTimes(3);
    expect(viewer.service.getState().phase).toBe("idle");
  });

  // Legacy: "closes the socket and stops all timers on unmount"
  it("closes the socket and stops all timers when the last subscriber leaves", async () => {
    const viewer = renderLive();
    const socket = sockets()[0];
    viewer.unsubscribe();
    await advance(0);

    expect(socket.close).toHaveBeenCalled();
    await advance(10_000);
    expect(snapshotMock()).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
    expect(stats.at(-1)?.subscribers).toBe(0);
    expect(states.at(-1)?.phase).toBe("idle");
  });
});

describe("preview service: intended changes beyond the legacy tests", () => {
  it("keeps the stream while status is merely not fresh (unknown is not disconnected)", async () => {
    useRelayTransport();
    renderLive();
    await advance(1500);
    expect(snapshotMock()).toHaveBeenCalledTimes(3);

    setCamera(null);
    await advance(1500);
    expect(snapshotMock()).toHaveBeenCalledTimes(5);
  });

  it("a remount within the same task keeps the socket", async () => {
    const viewer = renderLive();
    const socket = sockets()[0];
    viewer.unsubscribe();
    viewer.service.subscribe({ rateHz: 30 });
    await advance(0);
    expect(socket.close).not.toHaveBeenCalled();
    expect(sockets()).toHaveLength(1);
  });
});
