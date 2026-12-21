/*
 * The daemon's telemetry socket, /ws/telemetry, one per app (redesign plan
 * 4.6, 7.3, D12).
 *
 * - One connection however many components listen. Handlers subscribe by
 *   event type and get an unsubscribe back. A handler is never a dependency
 *   of the connection: the old useDaemonWS reopened the socket on every
 *   render because its handlers object was new each time.
 * - Ref-counted: the first subscriber opens it and the last one closes it,
 *   one tick later, so StrictMode's mount-unmount-mount and a route change
 *   that swaps listeners do not reopen it.
 * - Reconnects after 1, 2, 4, 8, then every 15 s. The backoff resets only
 *   when a connection delivers a message, so a server that accepts and drops
 *   at once is not retried every second.
 * - Fresh means open with a message in the last 3 s. The daemon sends
 *   TELEMETRY_UPDATE every second, so a socket that stays silent for 10 s,
 *   open or still handshaking, is treated as dead (a half-open TCP link after
 *   sleep or a Wi-Fi change can look open for minutes) and replaced.
 * - Measurements only (D12): equipment status comes from the 1 Hz poll in
 *   statusStore, not from TELEMETRY_UPDATE, whose ai.* summary carries
 *   placeholder zeros without a status (plan 4.6).
 */

import { useEffect, useEffectEvent, useSyncExternalStore } from "react";
import { env } from "@/env";
import { getHardwareTransport } from "@/lib/runtime";
import { selectedRelayDaemonId } from "@/lib/relaySession";

/** Event types the daemon sends on /ws/telemetry today (achernar-daemon main.rs, telemetry.rs). */
export type DaemonStreamEventType = "TELEMETRY_UPDATE" | "VISION_UPDATE" | "EQUIPMENT_EVENT";

/**
 * Focus events from the daemon's WsEvent schema (api/websocket.rs). Nothing
 * publishes them yet (backend ask 2); listeners are ready for when it does.
 */
export type FocusEventType =
  | "FOCUS_RUN_STARTED"
  | "FOCUS_RUN_STATE_CHANGED"
  | "FOCUS_SAMPLE_CAPTURED"
  | "FOCUS_PREDICTION_MADE"
  | "FOCUS_ACTION_PROPOSED"
  | "FOCUS_ACTION_VALIDATED"
  | "FOCUS_ACTION_EXECUTED"
  | "FOCUS_ACTION_REJECTED"
  | "FOCUS_FALLBACK_TRIGGERED"
  | "FOCUS_RUN_CONVERGED"
  | "FOCUS_RUN_FAILED"
  | "FOCUS_DRIFT_ALERT";

export type DaemonEventType = DaemonStreamEventType | FocusEventType;

/** Subscribe to every message. */
export const ANY_EVENT = "*";

/** A parsed socket message. Fields beyond `type` are unchecked: parse them where they are used. */
export interface DaemonMessage {
  type: string;
  [key: string]: unknown;
}

export type DaemonHandler = (message: DaemonMessage) => void;

/** Waits before reconnect attempts 1, 2, 3, 4 and 5 onwards. */
export const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000] as const;
/** A socket is fresh with a message this recent (plan 4.6). */
export const SOCKET_FRESH_MS = 3000;
/** An open socket this silent is replaced. */
export const SILENCE_TIMEOUT_MS = 10_000;
/** Message times are published at this resolution, so a busy stream does not re-render listeners per message. */
const LAST_MESSAGE_RESOLUTION_MS = 500;

/** The wait before a reconnect, given the failed attempts since the last good connection. */
export function backoffDelay(failedAttempts: number): number {
  const index = Math.min(Math.max(0, Math.floor(failedAttempts)), BACKOFF_MS.length - 1);
  return BACKOFF_MS[index];
}

function isLoopback(hostname: string): boolean {
  return hostname === "localhost" || hostname === "[::1]" || /^127(?:\.\d{1,3}){3}$/.test(hostname);
}

export interface TelemetrySocketUrlOptions {
  pageUrl: string;
  /** env.daemonWsUrl: absolute, or relative to the page behind the HTTPS proxy. */
  configuredUrl: string;
  /** Direct mode: hardware transport "daemon" (Tauri included) or enableBrowserDirectDaemon. */
  directDaemon: boolean;
}

/**
 * Where measurements come from (plan 4.6), following cameraPreviewWsUrl: the
 * socket is used when page and daemon are both on loopback, when direct mode
 * is configured, or when it is on the page's own origin (the HTTPS proxy
 * profile, plan 6.9). Otherwise a remote browser would dial its own localhost.
 * Never ws:// from an https page: the browser blocks it.
 */
export function telemetrySocketUrl(options: TelemetrySocketUrlOptions): string | null {
  try {
    const page = new URL(options.pageUrl);
    const socket = new URL(options.configuredUrl, page);
    if (socket.protocol === "http:") socket.protocol = "ws:";
    else if (socket.protocol === "https:") socket.protocol = "wss:";
    if (socket.protocol !== "ws:" && socket.protocol !== "wss:") return null;
    const loopback = isLoopback(page.hostname) && isLoopback(socket.hostname);
    const sameOrigin = socket.host === page.host;
    if (!options.directDaemon && !loopback && !sameOrigin) return null;
    if (page.protocol === "https:" && socket.protocol !== "wss:") return null;
    socket.hash = "";
    return socket.toString();
  } catch {
    return null;
  }
}

/** The URL for this page and build, or null when measurements are unreachable from here. */
export function defaultTelemetrySocketUrl(): string | null {
  if (typeof window === "undefined" || selectedRelayDaemonId()) return null;
  return telemetrySocketUrl({
    pageUrl: window.location.href,
    configuredUrl: env.daemonWsUrl,
    directDaemon: getHardwareTransport() === "daemon" || env.enableBrowserDirectDaemon,
  });
}

/**
 * - `unavailable`: no reachable URL from this page (relay-only); nothing is attempted.
 * - `idle`: nobody is listening.
 * - `connecting`, `open`.
 * - `waiting`: closed; the next attempt is at `retryAt`.
 */
export type SocketPhase = "unavailable" | "idle" | "connecting" | "open" | "waiting";

export interface SocketSnapshot {
  phase: SocketPhase;
  url: string | null;
  /** Wall time of the latest message on this connection (500 ms resolution); null before the first. */
  lastMessageAt: number | null;
  /** Failed attempts since a connection last delivered a message. */
  failedAttempts: number;
  /** When the next attempt starts, while waiting. */
  retryAt: number | null;
}

/** Open, with a message in the last 3 s (plan 4.6). */
export function socketFresh(snapshot: SocketSnapshot, now: number): boolean {
  return snapshot.phase === "open" && snapshot.lastMessageAt !== null && now - snapshot.lastMessageAt <= SOCKET_FRESH_MS;
}

export interface DaemonSocketOptions {
  /** Resolved at every attempt. */
  resolveUrl?: () => string | null;
  createSocket?: (url: string) => WebSocket;
  now?: () => number;
  silenceTimeoutMs?: number;
}

export interface DaemonSocket {
  /** Listen to one event type, or ANY_EVENT. Opens the socket while subscribed. Returns the unsubscribe. */
  subscribe(type: string, handler: DaemonHandler): () => void;
  /** Keep the socket open without handling messages (a status chip). Returns the release. */
  acquire(): () => void;
  getSnapshot(): SocketSnapshot;
  /** Snapshot changes, in the useSyncExternalStore shape. */
  onSnapshot(listener: () => void): () => void;
}

function parseMessage(data: unknown): DaemonMessage | null {
  if (typeof data !== "string") return null;
  try {
    const value: unknown = JSON.parse(data);
    if (value === null || typeof value !== "object" || Array.isArray(value)) return null;
    const type = (value as { type?: unknown }).type;
    return typeof type === "string" ? (value as DaemonMessage) : null;
  } catch {
    return null;
  }
}

export function createDaemonSocket(options: DaemonSocketOptions = {}): DaemonSocket {
  const resolveUrl = options.resolveUrl ?? defaultTelemetrySocketUrl;
  // Read the global at call time, so a test's stubbed WebSocket is used.
  const createSocket = options.createSocket ?? ((url: string) => new WebSocket(url));
  const now = options.now ?? (() => Date.now());
  const silenceMs = options.silenceTimeoutMs ?? SILENCE_TIMEOUT_MS;

  const handlers = new Map<string, Set<DaemonHandler>>();
  const listeners = new Set<() => void>();
  let refs = 0;
  let socket: WebSocket | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  let silenceTimer: ReturnType<typeof setTimeout> | null = null;
  let stopTimer: ReturnType<typeof setTimeout> | null = null;
  let snapshot: SocketSnapshot = { phase: "idle", url: null, lastMessageAt: null, failedAttempts: 0, retryAt: null };

  const publish = (patch: Partial<SocketSnapshot>) => {
    snapshot = { ...snapshot, ...patch };
    for (const listener of [...listeners]) listener();
  };

  const clear = (timer: ReturnType<typeof setTimeout> | null) => {
    if (timer !== null) clearTimeout(timer);
    return null;
  };

  // Detach first: a late event from a replaced socket must not touch state.
  const drop = () => {
    const current = socket;
    socket = null;
    silenceTimer = clear(silenceTimer);
    if (!current) return;
    current.onopen = null;
    current.onmessage = null;
    current.onerror = null;
    current.onclose = null;
    try {
      current.close();
    } catch {
      // Already closed or closing.
    }
  };

  const scheduleRetry = () => {
    if (refs === 0) {
      publish({ phase: "idle", lastMessageAt: null, retryAt: null });
      return;
    }
    const delay = backoffDelay(snapshot.failedAttempts);
    publish({ phase: "waiting", lastMessageAt: null, failedAttempts: snapshot.failedAttempts + 1, retryAt: now() + delay });
    retryTimer = setTimeout(() => {
      retryTimer = null;
      connect();
    }, delay);
  };

  const armSilence = () => {
    silenceTimer = clear(silenceTimer);
    silenceTimer = setTimeout(() => {
      silenceTimer = null;
      drop();
      scheduleRetry();
    }, silenceMs);
  };

  const dispatch = (message: DaemonMessage) => {
    for (const set of [handlers.get(message.type), handlers.get(ANY_EVENT)]) {
      if (!set) continue;
      for (const handler of [...set]) {
        // One failing listener must not starve the others of measurements.
        try {
          handler(message);
        } catch (error) {
          console.error(`daemonSocket: ${message.type} handler failed`, error);
        }
      }
    }
  };

  function connect() {
    retryTimer = clear(retryTimer);
    const url = resolveUrl();
    if (!url) {
      publish({ phase: "unavailable", url: null, lastMessageAt: null, retryAt: null });
      return;
    }
    let next: WebSocket;
    try {
      next = createSocket(url);
    } catch {
      // A malformed URL or a blocked scheme throws from the constructor.
      publish({ url });
      scheduleRetry();
      return;
    }
    socket = next;
    publish({ phase: "connecting", url, lastMessageAt: null, retryAt: null });
    // A handshake that never completes is also silence.
    armSilence();
    next.onopen = () => {
      publish({ phase: "open" });
      armSilence();
    };
    next.onmessage = (event: MessageEvent) => {
      // Any message is liveness; only well-formed ones are dispatched.
      const at = now();
      armSilence();
      if (
        snapshot.failedAttempts !== 0 ||
        snapshot.lastMessageAt === null ||
        at - snapshot.lastMessageAt >= LAST_MESSAGE_RESOLUTION_MS
      ) {
        publish({ lastMessageAt: at, failedAttempts: 0 });
      }
      const message = parseMessage(event.data);
      if (message) dispatch(message);
    };
    // An error is always followed by close; the retry is scheduled there.
    next.onerror = () => {};
    next.onclose = () => {
      drop();
      scheduleRetry();
    };
  }

  const stop = () => {
    retryTimer = clear(retryTimer);
    drop();
    publish({ phase: "idle", lastMessageAt: null, failedAttempts: 0, retryAt: null });
  };

  const acquire = () => {
    refs += 1;
    stopTimer = clear(stopTimer);
    if (refs === 1 && socket === null && retryTimer === null) connect();
    let released = false;
    return () => {
      if (released) return;
      released = true;
      refs -= 1;
      if (refs > 0) return;
      stopTimer = setTimeout(() => {
        stopTimer = null;
        if (refs === 0) stop();
      }, 0);
    };
  };

  return {
    subscribe(type, handler) {
      let set = handlers.get(type);
      if (!set) {
        set = new Set();
        handlers.set(type, set);
      }
      // Wrapped, so the same function subscribed twice is two subscriptions.
      const entry: DaemonHandler = (message) => handler(message);
      set.add(entry);
      const release = acquire();
      return () => {
        set.delete(entry);
        if (set.size === 0 && handlers.get(type) === set) handlers.delete(type);
        release();
      };
    },
    acquire,
    getSnapshot: () => snapshot,
    onSnapshot(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** The app's one telemetry socket. Nothing connects until something subscribes. */
export const daemonSocket = createDaemonSocket();

/**
 * Handle one or more event types. The handler may change every render; the
 * subscription (and the socket) does not.
 */
export function useDaemonEvent(
  types: string | readonly string[],
  handler: DaemonHandler,
  socket: DaemonSocket = daemonSocket,
): void {
  const onMessage = useEffectEvent(handler);
  const key = typeof types === "string" ? types : types.join("|");
  useEffect(() => {
    const unsubscribes = key.split("|").map((type) => socket.subscribe(type, (message) => onMessage(message)));
    return () => unsubscribes.forEach((unsubscribe) => unsubscribe());
  }, [key, socket]);
}

/** The socket's phase and liveness; keeps it open while mounted. Pair with useNow() for socketFresh. */
export function useDaemonSocketState(socket: DaemonSocket = daemonSocket): SocketSnapshot {
  useEffect(() => socket.acquire(), [socket]);
  return useSyncExternalStore(socket.onSnapshot, socket.getSnapshot, socket.getSnapshot);
}
