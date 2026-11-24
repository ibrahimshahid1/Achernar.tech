import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createPreviewService,
  socketRetryDelay,
  type DecodedImage,
  type PreviewCamera,
  type PreviewServiceDeps,
  type PreviewServiceState,
} from "./previewService";
import type { PreviewStats } from "./stats";
import { createThrottle } from "./throttle";

/*
 * The service's own rules (plan 6.1.2 "Pipeline"): reference-counted
 * subscribers with declared rates, latest-wins decode with at most one in
 * flight, skew samples, and UI publishing at 4 Hz or less. The transport
 * parity with the legacy view is in previewService.characterization.test.ts.
 */

const WALL_START = Date.UTC(2026, 10, 24, 2, 0, 0);

class FakeSocket {
  static all: FakeSocket[] = [];
  binaryType = "blob";
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  close = vi.fn();
  readonly url: string;
  constructor(url: string) {
    this.url = url;
    FakeSocket.all.push(this);
  }
}

function packet(timestampMs: number): ArrayBuffer {
  const buffer = new ArrayBuffer(24);
  const view = new DataView(buffer);
  view.setUint32(0, 960, true);
  view.setUint32(4, 640, true);
  view.setBigUint64(8, BigInt(timestampMs), true);
  view.setUint32(16, 1, true);
  return buffer;
}

interface Pending {
  resolve(image: DecodedImage): void;
  bytes: ArrayBuffer;
}

let camera: PreviewCamera | null;
let listeners: Set<() => void>;
let decodes: Pending[];
let decodeTotal: number;
let stats: Array<Partial<PreviewStats> & { at: number }>;
let states: PreviewServiceState[];

function deps(overrides: Partial<PreviewServiceDeps> = {}): PreviewServiceDeps {
  return {
    fetchSnapshot: vi.fn(async () => ({ width: 0, height: 0, data_base64: "" })),
    previewUrl: () => "ws://localhost:3030/api/v1/camera/stream",
    directDaemon: () => true,
    createSocket: (url) => new FakeSocket(url) as unknown as WebSocket,
    decode: (bytes) =>
      new Promise<DecodedImage>((resolve) => {
        decodeTotal += 1;
        decodes.push({ resolve, bytes });
      }),
    camera: {
      get: () => camera,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    },
    publishStats: (patch) => stats.push({ ...patch, at: performance.now() }),
    publishState: (state) => states.push(state),
    monoNow: () => performance.now(),
    wallNow: () => Date.now(),
    ...overrides,
  };
}

function openSocket() {
  const socket = FakeSocket.all.at(-1)!;
  socket.onopen?.();
  return {
    send: (ts: number) => socket.onmessage?.({ data: packet(ts) }),
  };
}

function image() {
  return { width: 960, height: 640, close: vi.fn() };
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date", "performance"] });
  vi.setSystemTime(WALL_START);
  FakeSocket.all = [];
  camera = { connected: true, connectionId: "c1", streaming: true };
  listeners = new Set();
  decodes = [];
  decodeTotal = 0;
  stats = [];
  states = [];
});

afterEach(() => {
  vi.useRealTimers();
});

describe("preview service: decode", () => {
  it("keeps at most one decode in flight and decodes only the newest waiting packet", async () => {
    const service = createPreviewService(deps());
    const frames: number[] = [];
    service.subscribe({ rateHz: 30, onFrame: (f) => frames.push(f.timestampMs!) });
    const ws = openSocket();
    const t0 = Date.now();

    ws.send(t0);
    await vi.advanceTimersByTimeAsync(40);
    ws.send(t0 + 40);
    await vi.advanceTimersByTimeAsync(40);
    ws.send(t0 + 80);
    await vi.advanceTimersByTimeAsync(40);
    ws.send(t0 + 120);
    expect(decodes).toHaveLength(1);

    const first = image();
    decodes[0].resolve(first);
    await vi.advanceTimersByTimeAsync(0);
    expect(first.close).toHaveBeenCalledTimes(1);
    // The packets at 40 and 80 ms were replaced by the one at 120 ms.
    expect(decodes).toHaveLength(2);
    decodes[1].resolve(image());
    await vi.advanceTimersByTimeAsync(0);
    expect(frames).toEqual([t0, t0 + 120]);
    // All four counted for freshness.
    expect(service.getState().fps).toBeGreaterThan(0);
  });

  it("decodes at the highest subscribed rate and counts the rest for freshness", async () => {
    const service = createPreviewService(deps());
    const sub = service.subscribe({ rateHz: 2 });
    const ws = openSocket();
    const t0 = Date.now();
    for (let i = 0; i < 30; i += 1) {
      ws.send(t0 + i * 33);
      await vi.advanceTimersByTimeAsync(33);
      while (decodes.length) decodes.shift()!.resolve(image());
      await vi.advanceTimersByTimeAsync(0);
    }
    // About 1 s of 30 fps input at 2 Hz: two or three decodes, not thirty.
    expect(decodeTotal).toBeGreaterThanOrEqual(2);
    expect(decodeTotal).toBeLessThanOrEqual(3);
    expect(service.getState().fps).toBeGreaterThan(25);
    expect(service.getState().displayedFps).toBeLessThanOrEqual(3);

    sub.setRate(30);
    const before = service.getState().displayedFps;
    // Rates are taken over 2 s, so run past the window.
    for (let i = 30; i < 100; i += 1) {
      ws.send(t0 + i * 33);
      await vi.advanceTimersByTimeAsync(33);
      while (decodes.length) decodes.shift()!.resolve(image());
      await vi.advanceTimersByTimeAsync(0);
    }
    expect(service.getState().displayedFps).toBeGreaterThan(before);
    expect(service.getState().displayedFps).toBeGreaterThan(25);
  });

  it("discards a decode that finishes after the frame was cleared", async () => {
    const service = createPreviewService(deps());
    const onFrame = vi.fn();
    const onClear = vi.fn();
    service.subscribe({ rateHz: 30, onFrame, onClear });
    const ws = openSocket();
    ws.send(Date.now());
    ws.send(Date.now() - 5000); // stale: clears
    const late = image();
    decodes[0].resolve(late);
    await vi.advanceTimersByTimeAsync(0);
    expect(onFrame).not.toHaveBeenCalled();
    expect(late.close).toHaveBeenCalledTimes(1);
  });
});

describe("preview service: subscribers", () => {
  it("opens one stream for many subscribers and closes it after the last leaves", async () => {
    const service = createPreviewService(deps());
    const a = service.subscribe({ rateHz: 30 });
    const b = service.subscribe({ rateHz: 2 });
    expect(FakeSocket.all).toHaveLength(1);
    expect(service.getState().subscribers).toBe(2);

    a.unsubscribe();
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeSocket.all[0].close).not.toHaveBeenCalled();
    expect(service.getState().subscribers).toBe(1);

    b.unsubscribe();
    b.unsubscribe();
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeSocket.all[0].close).toHaveBeenCalledTimes(1);
    expect(listeners.size).toBe(0);
    expect(vi.getTimerCount()).toBe(0);
    expect(stats.at(-1)).toMatchObject({ subscribers: 0, source: null, fps: null });
  });

  it("publishes waitingSince as the later of the first subscriber and live view turning on", async () => {
    camera = { connected: true, connectionId: "c1", streaming: false };
    const service = createPreviewService(deps());
    const subscribedAt = Date.now();
    service.subscribe({ rateHz: 30 });
    await vi.advanceTimersByTimeAsync(5000);
    expect(stats.at(-1)?.waitingSince).toBe(subscribedAt);

    camera = { connected: true, connectionId: "c1", streaming: true };
    const onAt = Date.now();
    listeners.forEach((l) => l());
    await vi.advanceTimersByTimeAsync(500);
    expect(stats.at(-1)?.waitingSince).toBe(onAt);
  });
});

describe("preview service: clock skew and publishing", () => {
  it("publishes a steady offset when frames arrive but fail freshness", async () => {
    const service = createPreviewService(deps());
    service.subscribe({ rateHz: 30 });
    const ws = openSocket();
    for (let i = 0; i < 10; i += 1) {
      ws.send(Date.now() - 4200);
      await vi.advanceTimersByTimeAsync(100);
    }
    await vi.advanceTimersByTimeAsync(500);
    const last = stats.at(-1)!;
    expect(last.consistentSkewMs).toBeCloseTo(4200, -1);
    expect(last.medianOffsetMs).toBeCloseTo(4200, -1);
    expect(service.getState().frameShown).toBe(false);
  });

  it("publishes to the UI at 4 Hz or less while 30 fps arrive", async () => {
    const service = createPreviewService(deps({ decode: async () => image() }));
    service.subscribe({ rateHz: 30 });
    const ws = openSocket();
    stats = [];
    for (let i = 0; i < 90; i += 1) {
      ws.send(Date.now());
      await vi.advanceTimersByTimeAsync(33);
    }
    // ~3 s of frames: at most one publish per 250 ms, plus the leading one.
    expect(stats.length).toBeLessThanOrEqual(13);
    const gaps = stats.slice(1).map((s, i) => s.at - stats[i].at);
    expect(Math.min(...gaps)).toBeGreaterThanOrEqual(249);
  });

  it("backs off socket retries 1, 2, 4, 8, then 15 s", () => {
    expect([1, 2, 3, 4, 5, 9].map(socketRetryDelay)).toEqual([1000, 2000, 4000, 8000, 15000, 15000]);
  });

  it("throttle: leading flush, one trailing flush per interval", () => {
    const flush = vi.fn();
    const t = createThrottle(flush, 250, () => performance.now());
    t.mark();
    expect(flush).toHaveBeenCalledTimes(1);
    t.mark();
    t.mark();
    expect(flush).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(250);
    expect(flush).toHaveBeenCalledTimes(2);
    t.mark();
    t.cancel();
    vi.advanceTimersByTime(1000);
    expect(flush).toHaveBeenCalledTimes(2);
  });
});
