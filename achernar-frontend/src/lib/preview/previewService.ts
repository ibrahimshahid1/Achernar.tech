/*
 * The live preview stream (redesign plan 6.1.2 "Pipeline", 4.6, 7.3).
 *
 * One service for the whole page, with reference-counted subscribers
 * (Observe, Focus, later the Overview thumbnail). Each subscriber declares
 * the rate it needs; frames are decoded only at the highest declared rate.
 * The stream opens while at least one subscriber is mounted and fresh status
 * shows a connected camera, and closes when the last subscriber leaves.
 *
 *   WebSocket ArrayBuffer (direct) or relayed base64 snapshot
 *   → decodePreviewFrame / sourcePreviewFresh / PreviewFrameTracker.accept
 *     (lib/cameraPreview.ts, unchanged)
 *   → latest-wins createImageBitmap, at most one decode in flight
 *   → subscribers' onFrame (synchronous upload), then bitmap.close()
 *
 * React state is never touched per frame. The service publishes what the UI
 * reads (lib/preview/stats.ts, and `usePreviewServiceStore` below) through a
 * 4 Hz throttle.
 *
 * Transport rules carried over from MjpegLiveView (characterization tests in
 * previewService.characterization.test.ts):
 * - The `/camera/stream` socket is used where cameraPreviewWsUrl allows it;
 *   otherwise snapshots are polled through the command transport at once.
 * - A socket that has not opened after 3 s, or that errors or closes, falls
 *   back to snapshot polling every 750 ms, each poll scheduled only after the
 *   previous one settles.
 * - Duplicate and older timestamps are dropped and not counted to fps; a
 *   frame that fails source freshness, or no fresh frame for more than 3 s,
 *   clears the frame.
 * - A new connection id tears the stream down and starts again with a new
 *   frame tracker; a disconnected camera stops it.
 *
 * Intended changes (plan M3 note, 8.1 rule 6):
 * - The socket is retried with backoff (1, 2, 4, 8, then 15 s) while
 *   snapshots keep the picture going, and at once when live view turns on.
 * - Status that is merely not fresh (stale or failed) keeps the stream as it
 *   is: unknown is not "disconnected". Only fresh status showing no camera
 *   stops it.
 * - Start lives in the Camera tab and the viewport, through the command
 *   runner, with the selected format index.
 */

import { create } from "zustand";
import { achernarApi } from "@/api/achernar";
import { env } from "@/env";
import { cameraPreviewWsUrl, decodePreviewFrame, PreviewFrameTracker, shouldShowPreview, sourcePreviewFresh } from "@/lib/cameraPreview";
import { getHardwareTransport } from "@/lib/runtime";
import { selectedRelayDaemonId } from "@/lib/relaySession";
import { consistentSkewMs, createSkewTracker, type SkewTracker } from "@/lib/telemetry/clock";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import {
  DECODE_SAMPLE_COUNT, EMPTY_PREVIEW_STATS, p95Decode, publishPreviewStats, usePreviewDiagnostics,
  type PreviewDiagnostics, type PreviewStats,
} from "./stats";
import { createThrottle } from "./throttle";

/** A socket that has not opened by then falls back to snapshots (MjpegLiveView). */
export const SOCKET_OPEN_TIMEOUT_MS = 3000;
/** Snapshot cadence: the next poll starts this long after the previous one settles. */
export const SNAPSHOT_INTERVAL_MS = 750;
/** The expiry check runs this often (MjpegLiveView's stats tick). */
export const STATS_TICK_MS = 500;
/** Socket retries after a fallback: attempts 1, 2, 3, 4 and 5 onwards (plan 4.6). */
export const SOCKET_RETRY_MS = [1000, 2000, 4000, 8000, 15000] as const;
/** Rates are measured over this window, like PreviewFrameTracker. */
const RATE_WINDOW_MS = 2000;
/**
 * Decode credits: the average stays at the highest declared rate, and up to
 * two frames may come back to back, so arrival jitter does not drop frames.
 */
const DECODE_BURST = 2;
/** Observe asks for every frame the camera sends, up to 30 fps (plan 6.1.2). */
export const OBSERVE_RATE_HZ = 30;

export function socketRetryDelay(failedAttempts: number): number {
  const index = Math.min(Math.max(0, failedAttempts - 1), SOCKET_RETRY_MS.length - 1);
  return SOCKET_RETRY_MS[index];
}

/** The camera as fresh status shows it; `null` while status is not fresh (unknown). */
export interface PreviewCamera {
  connected: boolean;
  connectionId: string | null;
  /** The daemon's live-view flag (`streaming`). */
  streaming: boolean;
}

export type PreviewPhase =
  /** No stream: no subscriber, or no camera. */
  | "idle"
  /** The first socket attempt is connecting. */
  | "connecting"
  /** A transport is up, but no fresh frame is shown. */
  | "waiting"
  /** A fresh frame is shown. */
  | "live";

/** `socket`: the /camera/stream WebSocket. `snapshot`: direct-daemon snapshot polling. `relay`: relayed snapshots. */
export type PreviewTransport = "socket" | "snapshot" | "relay";

/** What a decode produces: an ImageBitmap in the browser. */
export interface DecodedImage {
  readonly width: number;
  readonly height: number;
  close?(): void;
}

export interface PreviewFrame {
  /** Valid only during `onFrame`: the service closes it afterwards. Upload it synchronously. */
  image: DecodedImage;
  width: number;
  height: number;
  /** The daemon's source timestamp, epoch ms. */
  timestampMs: number | undefined;
  /** Wall time the packet arrived, epoch ms. */
  receivedAt: number;
  /** The original encoded bytes (true colour), for "Save preview JPEG". */
  bytes: ArrayBuffer;
  mimeType: string;
  transport: PreviewTransport;
}

export interface PreviewSubscriber {
  /** The decode rate this subscriber needs, in frames per second. */
  rateHz: number;
  onFrame?(frame: PreviewFrame): void;
  /** The shown frame is no longer fresh: clear it. */
  onClear?(): void;
}

export interface PreviewSubscription {
  unsubscribe(): void;
  setRate(rateHz: number): void;
}

/** The service's state for the UI. Published at 4 Hz or less. */
export interface PreviewServiceState {
  phase: PreviewPhase;
  transport: PreviewTransport | null;
  /** A fresh frame has been decoded and handed to subscribers, and not cleared since. */
  frameShown: boolean;
  /** The connection the open stream belongs to. */
  connectionId: string | null;
}

export const IDLE_PREVIEW_STATE: Readonly<PreviewServiceState> = {
  phase: "idle",
  transport: null,
  frameShown: false,
  connectionId: null,
};

export const usePreviewServiceStore = create<PreviewServiceState>(() => ({ ...IDLE_PREVIEW_STATE }));

export interface SnapshotPayload {
  mime_type?: string;
  format?: string;
  width: number;
  height: number;
  frame_counter?: number;
  /** Seconds, as the daemon sends it. */
  timestamp?: number;
  data_base64: string;
}

export interface PreviewServiceDeps {
  fetchSnapshot(): Promise<SnapshotPayload>;
  /** The /camera/stream URL for this page, or null when frames must come as snapshots. Read per stream. */
  previewUrl(): string | null;
  /** Direct-daemon mode: a snapshot fallback is labelled "snapshot", the relay path "relay". */
  directDaemon(): boolean;
  createSocket(url: string): WebSocket;
  decode(bytes: ArrayBuffer, mimeType: string): Promise<DecodedImage>;
  camera: {
    get(): PreviewCamera | null;
    subscribe(listener: () => void): () => void;
  };
  publishStats(patch: Partial<PreviewStats>): void;
  publishState(state: PreviewServiceState): void;
  publishDiagnostic?(sample: PreviewDiagnostics): void;
  /** Monotonic ms (performance.now), for expiry and rates. */
  monoNow(): number;
  /** Wall ms (Date.now), for source freshness and published times. */
  wallNow(): number;
}

export interface PreviewService {
  subscribe(subscriber: PreviewSubscriber): PreviewSubscription;
  /** Unthrottled state, for tests and Diagnostics. */
  getState(): PreviewServiceState & { fps: number; displayedFps: number; subscribers: number; width: number | null; height: number | null };
  /** Re-read the camera from its source (the service also listens to it). */
  refreshCamera(): void;
}

interface PendingDecode {
  bytes: ArrayBuffer;
  mimeType: string;
  width: number;
  height: number;
  timestampMs: number | undefined;
  receivedAt: number;
  transport: PreviewTransport;
}

interface Stream {
  connectionId: string;
  url: string | null;
  disposed: boolean;
  /** Where frames are taken from now. */
  source: "socket" | "snapshot" | null;
  /** The socket attempt in progress or open; messages from any other socket are ignored. */
  ws: WebSocket | null;
  wsOpen: boolean;
  connectionTimer?: ReturnType<typeof setTimeout>;
  retryTimer?: ReturnType<typeof setTimeout>;
  failedSocketAttempts: number;
  snapshotChain: number;
  snapshotActive: boolean;
  snapshotTimer?: ReturnType<typeof setTimeout>;
  statsTimer?: ReturnType<typeof setInterval>;
  tracker: PreviewFrameTracker;
  skew: SkewTracker;
  lastSkewSourceMs: number;
  /** performance.now() of the last frame that passed the freshness checks; null once cleared. */
  lastFreshMono: number | null;
  /** Date.now() of the same frame; kept after a clear for "No fresh frame for n s". */
  lastFreshWall: number | null;
  width: number | null;
  height: number | null;
  encoding: string | null;
  frameShown: boolean;
  fps: number;
  // Decode: latest wins, one in flight, at the highest subscribed rate.
  pending: PendingDecode | null;
  inFlight: boolean;
  /** Decode credits, refilled at the highest declared rate. */
  credits: number;
  creditsAt: number;
  decodeTimer?: ReturnType<typeof setTimeout>;
  /** Bumped by a clear: an in-flight decode from before it is discarded. */
  generation: number;
  delivered: number[];
  duplicateOrOlder: number;
  decodeSamples: Float32Array;
  decodeCount: number;
}

function base64ToBuffer(data: string): ArrayBuffer {
  const raw = atob(data);
  const buffer = new ArrayBuffer(raw.length);
  const bytes = new Uint8Array(buffer);
  for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
  return buffer;
}

function encodingOf(mimeType: string): string {
  const sub = mimeType.split("/")[1]?.toUpperCase() ?? "";
  return sub === "JPG" ? "JPEG" : sub || "JPEG";
}

function rateOver(times: number[], now: number): number {
  while (times.length && times[0] < now - RATE_WINDOW_MS) times.shift();
  if (times.length < 2) return 0;
  const elapsed = now - times[0];
  return elapsed > 0 ? ((times.length - 1) * 1000) / elapsed : 0;
}

export function createPreviewService(deps: PreviewServiceDeps): PreviewService {
  const subscribers = new Map<number, PreviewSubscriber>();
  let nextId = 1;
  let camera: PreviewCamera | null = null;
  let unbindCamera: (() => void) | null = null;
  let stream: Stream | null = null;
  let closeTimer: ReturnType<typeof setTimeout> | null = null;
  /** Wall time the first current subscriber arrived. */
  let subscribedAt: number | null = null;
  /** Wall time live view was last seen turning on. */
  let streamingSince: number | null = null;

  const maxRate = () => {
    let rate = 0;
    for (const sub of subscribers.values()) rate = Math.max(rate, sub.rateHz);
    return Math.max(0.1, rate);
  };

  const phaseOf = (s: Stream | null): PreviewPhase => {
    if (!s) return "idle";
    if (s.frameShown) return "live";
    if (s.source === null) return "connecting";
    return "waiting";
  };

  const transportOf = (s: Stream | null): PreviewTransport | null => {
    if (!s || s.source === null) return s?.url ? "socket" : null;
    if (s.source === "socket") return "socket";
    return deps.directDaemon() ? "snapshot" : "relay";
  };

  const currentState = (): PreviewServiceState => ({
    phase: phaseOf(stream),
    transport: transportOf(stream),
    frameShown: stream?.frameShown ?? false,
    connectionId: stream?.connectionId ?? null,
  });

  const waitingSince = (): number | null => {
    if (subscribedAt === null) return null;
    if (!camera?.streaming || streamingSince === null) return subscribedAt;
    return Math.max(subscribedAt, streamingSince);
  };

  function publishNow() {
    const s = stream;
    const now = deps.wallNow();
    const mono = deps.monoNow();
    const estimate = s?.skew.estimate(now);
    const medianOffsetMs = estimate?.offsetMs ?? null;
    const skewMs = estimate ? consistentSkewMs(estimate, now) : null;
    const transport = transportOf(s);
    const displayedFps = s ? rateOver(s.delivered, mono) : null;
    if (s && estimate && estimate.latestAt !== null && transport) {
      deps.publishDiagnostic?.({
        at: estimate.latestAt,
        transport,
        offsetMs: medianOffsetMs,
        skewMs,
        samples: estimate.samples,
        freshFps: s.fps,
        deliveredFps: displayedFps ?? 0,
        duplicateOrOlder: s.duplicateOrOlder,
        decodeP95: p95Decode(s.decodeSamples, s.decodeCount),
      });
    }
    deps.publishStats({
      subscribers: subscribers.size,
      source: s ? (transport === "socket" ? "live" : transport === null ? null : "relay") : null,
      waitingSince: waitingSince(),
      lastFreshFrameAt: s?.lastFreshWall ?? null,
      fps: s ? s.fps : null,
      displayedFps,
      width: s?.width ?? null,
      height: s?.height ?? null,
      encoding: s?.encoding ?? null,
      medianOffsetMs,
      consistentSkewMs: skewMs,
    });
    deps.publishState(currentState());
  }

  const publisher = createThrottle(publishNow, undefined, deps.monoNow);

  const changed = () => publisher.mark();

  // ── Frames ─────────────────────────────────────────────────────────────

  function clearFrame(s: Stream) {
    s.lastFreshMono = null;
    s.pending = null;
    s.generation += 1;
    s.fps = 0;
    const wasShown = s.frameShown;
    s.frameShown = false;
    if (s.decodeTimer !== undefined) {
      clearTimeout(s.decodeTimer);
      s.decodeTimer = undefined;
    }
    if (wasShown) {
      for (const sub of subscribers.values()) {
        try {
          sub.onClear?.();
        } catch (error) {
          console.error(error);
        }
      }
    }
    changed();
  }

  function deliver(s: Stream, item: PendingDecode, image: DecodedImage) {
    s.frameShown = true;
    const frame: PreviewFrame = { image, ...item };
    for (const sub of subscribers.values()) {
      try {
        sub.onFrame?.(frame);
      } catch (error) {
        console.error(error);
      }
    }
    image.close?.();
    s.delivered.push(deps.monoNow());
    changed();
  }

  function pump(s: Stream) {
    if (s.disposed || s.inFlight || !s.pending || s.decodeTimer !== undefined) return;
    const now = deps.monoNow();
    const rate = maxRate();
    s.credits = Math.min(DECODE_BURST, s.credits + ((now - s.creditsAt) * rate) / 1000);
    s.creditsAt = now;
    if (s.credits < 1) {
      // Over the declared rate: the packet waits (and may be replaced by a newer one).
      s.decodeTimer = setTimeout(() => {
        s.decodeTimer = undefined;
        pump(s);
      }, Math.max(1, ((1 - s.credits) * 1000) / rate));
      return;
    }
    const item = s.pending;
    s.pending = null;
    s.inFlight = true;
    s.credits -= 1;
    const generation = s.generation;
    deps.decode(item.bytes, item.mimeType).then(
      (image) => {
        s.inFlight = false;
        if (s.disposed || generation !== s.generation) {
          image.close?.();
        } else {
          s.decodeSamples[s.decodeCount % DECODE_SAMPLE_COUNT] = deps.monoNow() - now;
          s.decodeCount += 1;
          deliver(s, item, image);
        }
        pump(s);
      },
      () => {
        // An undecodable JPEG shows nothing; the next packet replaces it.
        s.inFlight = false;
        pump(s);
      },
    );
  }

  /** The shared freshness path. Returns true when the frame was accepted. */
  function acceptFrame(s: Stream, timestampMs: number | undefined, counter: number | undefined): boolean {
    const wall = deps.wallNow();
    if (timestampMs !== undefined && Number.isFinite(timestampMs) && timestampMs > s.lastSkewSourceMs) {
      // Every distinct frame feeds the skew estimate, passing freshness or not.
      s.lastSkewSourceMs = timestampMs;
      s.skew.add(timestampMs, wall);
    }
    if (!sourcePreviewFresh(timestampMs, wall)) {
      clearFrame(s);
      return false;
    }
    const mono = deps.monoNow();
    if (!s.tracker.accept(timestampMs, mono, counter)) {
      s.duplicateOrOlder += 1;
      return false;
    }
    s.lastFreshMono = mono;
    s.lastFreshWall = wall;
    return true;
  }

  function offer(s: Stream, item: PendingDecode) {
    s.width = item.width;
    s.height = item.height;
    s.encoding = encodingOf(item.mimeType);
    s.pending = item;
    changed();
    pump(s);
  }

  // ── Transports ─────────────────────────────────────────────────────────

  function stopSnapshots(s: Stream) {
    s.snapshotActive = false;
    s.snapshotChain += 1;
    if (s.snapshotTimer !== undefined) clearTimeout(s.snapshotTimer);
    s.snapshotTimer = undefined;
  }

  function startSnapshots(s: Stream) {
    if (s.disposed || s.snapshotActive) return;
    s.snapshotActive = true;
    s.source = "snapshot";
    const chain = ++s.snapshotChain;
    const dead = () => s.disposed || chain !== s.snapshotChain;
    changed();

    const poll = async () => {
      try {
        const snapshot = await deps.fetchSnapshot();
        if (dead() || !snapshot.data_base64) return;
        const timestampMs = snapshot.timestamp === undefined ? undefined : Math.floor(snapshot.timestamp * 1000);
        if (!acceptFrame(s, timestampMs, snapshot.frame_counter)) return;
        offer(s, {
          bytes: base64ToBuffer(snapshot.data_base64),
          mimeType: snapshot.mime_type || "image/jpeg",
          width: snapshot.width,
          height: snapshot.height,
          timestampMs,
          receivedAt: deps.wallNow(),
          transport: deps.directDaemon() ? "snapshot" : "relay",
        });
      } catch {
        // A failed or slow relay request: keep polling at the same cadence.
      } finally {
        // Wait for the previous response before polling again. Slow relay
        // requests must never overlap or reorder the images.
        if (!dead()) s.snapshotTimer = setTimeout(poll, SNAPSHOT_INTERVAL_MS);
      }
    };
    void poll();
  }

  function dropSocket(s: Stream) {
    if (s.connectionTimer !== undefined) clearTimeout(s.connectionTimer);
    s.connectionTimer = undefined;
    const ws = s.ws;
    s.ws = null;
    s.wsOpen = false;
    ws?.close();
  }

  function scheduleSocketRetry(s: Stream) {
    if (s.disposed || !s.url) return;
    if (s.retryTimer !== undefined) clearTimeout(s.retryTimer);
    s.retryTimer = setTimeout(() => {
      s.retryTimer = undefined;
      openSocket(s);
    }, socketRetryDelay(s.failedSocketAttempts));
  }

  function socketFailed(s: Stream, attempt: WebSocket | null) {
    if (s.disposed || (attempt !== null && s.ws !== attempt)) return;
    dropSocket(s);
    s.failedSocketAttempts += 1;
    if (s.source === "socket") s.source = null;
    startSnapshots(s);
    scheduleSocketRetry(s);
    changed();
  }

  function openSocket(s: Stream) {
    if (s.disposed || !s.url || s.ws) return;
    let ws: WebSocket;
    try {
      ws = deps.createSocket(s.url);
    } catch {
      socketFailed(s, null);
      return;
    }
    s.ws = ws;
    s.wsOpen = false;
    ws.binaryType = "arraybuffer";
    s.connectionTimer = setTimeout(() => socketFailed(s, ws), SOCKET_OPEN_TIMEOUT_MS);
    ws.onopen = () => {
      if (s.disposed || s.ws !== ws) return;
      if (s.connectionTimer !== undefined) clearTimeout(s.connectionTimer);
      s.connectionTimer = undefined;
      s.wsOpen = true;
      // The socket takes over from snapshots; the shown frame expires on its own.
      stopSnapshots(s);
      s.source = "socket";
      changed();
    };
    ws.onerror = () => socketFailed(s, ws);
    ws.onclose = () => socketFailed(s, ws);
    ws.onmessage = (event: MessageEvent) => {
      if (s.disposed || s.ws !== ws || !s.wsOpen || !(event.data instanceof ArrayBuffer)) return;
      // A message proves the connection: the next failure starts the backoff over.
      s.failedSocketAttempts = 0;
      const frame = decodePreviewFrame(event.data);
      if (!frame) {
        clearFrame(s);
        return;
      }
      if (!acceptFrame(s, frame.timestampMs, undefined)) return;
      offer(s, {
        bytes: frame.bytes,
        mimeType: "image/jpeg",
        width: frame.width,
        height: frame.height,
        timestampMs: frame.timestampMs,
        receivedAt: deps.wallNow(),
        transport: "socket",
      });
    };
  }

  function tick(s: Stream) {
    if (s.disposed) return;
    const mono = deps.monoNow();
    s.fps = s.tracker.fps(mono);
    if (s.lastFreshMono !== null && !shouldShowPreview(true, s.lastFreshMono, mono)) clearFrame(s);
    publisher.mark();
  }

  function openStream(connectionId: string) {
    const s: Stream = {
      connectionId,
      url: deps.previewUrl(),
      disposed: false,
      source: null,
      ws: null,
      wsOpen: false,
      failedSocketAttempts: 0,
      snapshotChain: 0,
      snapshotActive: false,
      tracker: new PreviewFrameTracker(),
      skew: createSkewTracker(),
      lastSkewSourceMs: -Infinity,
      lastFreshMono: null,
      lastFreshWall: null,
      width: null,
      height: null,
      encoding: null,
      frameShown: false,
      fps: 0,
      pending: null,
      inFlight: false,
      credits: 1,
      creditsAt: deps.monoNow(),
      generation: 0,
      delivered: [],
      duplicateOrOlder: 0,
      decodeSamples: new Float32Array(DECODE_SAMPLE_COUNT),
      decodeCount: 0,
    };
    stream = s;
    s.statsTimer = setInterval(() => tick(s), STATS_TICK_MS);
    if (s.url) openSocket(s);
    else startSnapshots(s);
    changed();
  }

  function closeStream() {
    const s = stream;
    if (!s) return;
    stream = null;
    s.disposed = true;
    if (s.statsTimer !== undefined) clearInterval(s.statsTimer);
    if (s.retryTimer !== undefined) clearTimeout(s.retryTimer);
    if (s.decodeTimer !== undefined) clearTimeout(s.decodeTimer);
    stopSnapshots(s);
    dropSocket(s);
    s.pending = null;
    s.generation += 1;
    if (s.frameShown) {
      s.frameShown = false;
      for (const sub of subscribers.values()) {
        try {
          sub.onClear?.();
        } catch (error) {
          console.error(error);
        }
      }
    }
  }

  // ── Camera and subscribers ─────────────────────────────────────────────

  function reconcile() {
    const want = subscribers.size > 0 && camera?.connected === true;
    const key = want && camera ? (camera.connectionId ?? "") : null;
    if (stream && (key === null || stream.connectionId !== key)) closeStream();
    if (key !== null && !stream) openStream(key);
    changed();
  }

  function readCamera() {
    const next = deps.camera.get();
    // Unknown (status not fresh) keeps the stream as it is.
    if (next === null) return;
    const rising = next.streaming && !camera?.streaming;
    if (rising) streamingSince = deps.wallNow();
    const before = camera;
    camera = next;
    if (
      before && before.connected === next.connected && before.connectionId === next.connectionId
      && before.streaming === next.streaming
    ) {
      return;
    }
    reconcile();
    // Live view just turned on: try the socket now rather than at the next backoff step.
    const s = stream;
    if (rising && s && s.url && !s.ws && s.source !== "socket") {
      if (s.retryTimer !== undefined) clearTimeout(s.retryTimer);
      s.retryTimer = undefined;
      s.failedSocketAttempts = 0;
      openSocket(s);
    }
  }

  function finalClose() {
    closeTimer = null;
    if (subscribers.size > 0) return;
    unbindCamera?.();
    unbindCamera = null;
    camera = null;
    streamingSince = null;
    subscribedAt = null;
    closeStream();
    publisher.cancel();
    deps.publishStats({ ...EMPTY_PREVIEW_STATS });
    deps.publishState({ ...IDLE_PREVIEW_STATE });
  }

  return {
    subscribe(subscriber) {
      const id = nextId++;
      subscribers.set(id, { ...subscriber });
      if (closeTimer !== null) {
        clearTimeout(closeTimer);
        closeTimer = null;
      }
      if (subscribers.size === 1 && subscribedAt === null) subscribedAt = deps.wallNow();
      if (!unbindCamera) unbindCamera = deps.camera.subscribe(readCamera);
      readCamera();
      reconcile();
      let active = true;
      return {
        unsubscribe() {
          if (!active) return;
          active = false;
          subscribers.delete(id);
          if (subscribers.size > 0) {
            changed();
            return;
          }
          // One macrotask later, so a remount (StrictMode, a route that swaps
          // viewers) keeps the socket instead of reopening it.
          if (closeTimer === null) closeTimer = setTimeout(finalClose, 0);
        },
        setRate(rateHz) {
          const sub = subscribers.get(id);
          if (sub) sub.rateHz = rateHz;
        },
      };
    },
    getState() {
      const s = stream;
      const mono = deps.monoNow();
      return {
        ...currentState(),
        fps: s ? s.tracker.fps(mono) : 0,
        displayedFps: s ? rateOver(s.delivered, mono) : 0,
        subscribers: subscribers.size,
        width: s?.width ?? null,
        height: s?.height ?? null,
      };
    },
    refreshCamera: readCamera,
  };
}

// ── The app's instance ───────────────────────────────────────────────────

function directDaemon(): boolean {
  return getHardwareTransport() === "daemon" || env.enableBrowserDirectDaemon;
}

/** The camera block of fresh status; null while status is not fresh. */
export function cameraFromStatus(): PreviewCamera | null {
  const data = useStatusStore.getState().data;
  if (!data) return null;
  const cam = data.camera;
  if (!cam || cam.connected !== true) return { connected: false, connectionId: null, streaming: false };
  return {
    connected: true,
    connectionId: cam.connection_id ?? null,
    streaming: cam.streaming ?? cam.status === "streaming",
  };
}

export function defaultPreviewDeps(): PreviewServiceDeps {
  return {
    fetchSnapshot: () => achernarApi.cameraSnapshot(),
    previewUrl: () =>
      typeof window === "undefined" || selectedRelayDaemonId()
        ? null
        : cameraPreviewWsUrl({
            pageUrl: window.location.href,
            daemonApiBase: env.daemonApiBase,
            directDaemon: directDaemon(),
            explicitWsUrl: env.cameraPreviewWs,
          }),
    directDaemon,
    createSocket: (url) => new WebSocket(url),
    decode: (bytes, mimeType) => createImageBitmap(new Blob([bytes], { type: mimeType })),
    camera: {
      get: cameraFromStatus,
      subscribe: (listener) => useStatusStore.subscribe(listener),
    },
    publishStats: publishPreviewStats,
    publishState: (state) => usePreviewServiceStore.setState(state),
    publishDiagnostic: (sample) => usePreviewDiagnostics.setState({ sample }),
    monoNow: () => performance.now(),
    wallNow: () => Date.now(),
  };
}

export const previewService: PreviewService = createPreviewService(defaultPreviewDeps());
