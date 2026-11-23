// @vitest-environment jsdom
import { act, render } from "@testing-library/react";
import { createElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ANY_EVENT,
  backoffDelay,
  BACKOFF_MS,
  createDaemonSocket,
  SILENCE_TIMEOUT_MS,
  socketFresh,
  telemetrySocketUrl,
  useDaemonEvent,
  type DaemonMessage,
  type DaemonSocket,
} from "./daemonSocket";

const URL_LOCAL = "ws://localhost:3030/ws/telemetry";

/** A WebSocket stand-in: tests drive open, message and close by hand. */
class MockWebSocket {
  static instances: MockWebSocket[] = [];
  readonly url: string;
  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  close() {
    this.closed = true;
  }

  open() {
    this.onopen?.(new Event("open"));
  }

  receive(data: unknown) {
    this.onmessage?.(new MessageEvent("message", { data: typeof data === "string" ? data : JSON.stringify(data) }));
  }

  /** The server or network drops the connection (error, then close). */
  fail() {
    this.closed = true;
    this.onerror?.(new Event("error"));
    this.onclose?.(new CloseEvent("close"));
  }

  static latest(): MockWebSocket {
    const socket = MockWebSocket.instances.at(-1);
    if (!socket) throw new Error("no socket was created");
    return socket;
  }
}

const live = () => MockWebSocket.instances.filter((s) => !s.closed);

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(1_000_000);
  MockWebSocket.instances = [];
  vi.stubGlobal("WebSocket", MockWebSocket);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const make = (resolveUrl: () => string | null = () => URL_LOCAL) => createDaemonSocket({ resolveUrl });

describe("telemetrySocketUrl (plan 4.6 reachability)", () => {
  const configured = "ws://localhost:3030/ws/telemetry";
  it.each([
    ["loopback page and daemon", "http://localhost:5173/observe", configured, false, configured],
    ["127.x loopback page", "http://127.0.0.1:5173/", configured, false, configured],
    ["remote page dials its own localhost: no", "http://192.168.1.20:5173/", configured, false, null],
    ["remote page in direct mode", "http://192.168.1.20:5173/", "ws://192.168.1.5:3030/ws/telemetry", true, "ws://192.168.1.5:3030/ws/telemetry"],
    ["remote page, LAN daemon, relay mode: no", "http://192.168.1.20:5173/", "ws://192.168.1.5:3030/ws/telemetry", false, null],
    ["https page never opens ws://", "https://localhost:5173/", configured, true, null],
    ["https page, wss daemon, direct", "https://rig.local/", "wss://rig.local:3443/ws/telemetry", true, "wss://rig.local:3443/ws/telemetry"],
    ["https proxy profile, relative URL", "https://rig.local/observe", "/daemon/ws/telemetry", false, "wss://rig.local/daemon/ws/telemetry"],
    ["plain proxy, relative URL", "http://rig.local:8080/", "/daemon/ws/telemetry", false, "ws://rig.local:8080/daemon/ws/telemetry"],
    ["not a socket scheme", "http://localhost:5173/", "ftp://localhost/x", true, null],
    ["unparseable page", "not a url", configured, true, null],
  ])("%s", (_label, pageUrl, configuredUrl, directDaemon, expected) => {
    expect(telemetrySocketUrl({ pageUrl, configuredUrl, directDaemon })).toBe(expected);
  });
});

describe("backoff", () => {
  it("waits 1, 2, 4, 8, then 15 s at most", () => {
    expect([0, 1, 2, 3, 4, 5, 9].map(backoffDelay)).toEqual([1000, 2000, 4000, 8000, 15000, 15000, 15000]);
    expect(BACKOFF_MS.at(-1)).toBe(15000);
  });
});

describe("daemonSocket", () => {
  it("opens one connection for every subscriber and dispatches by type", () => {
    const socket = make();
    const vision: DaemonMessage[] = [];
    const all: string[] = [];
    const offVision = socket.subscribe("VISION_UPDATE", (m) => vision.push(m));
    const offAll = socket.subscribe(ANY_EVENT, (m) => all.push(m.type));
    expect(MockWebSocket.instances).toHaveLength(1);
    expect(MockWebSocket.latest().url).toBe(URL_LOCAL);
    expect(socket.getSnapshot().phase).toBe("connecting");

    const ws = MockWebSocket.latest();
    ws.open();
    ws.receive({ type: "TELEMETRY_UPDATE", payload: {} });
    ws.receive({ type: "VISION_UPDATE", observation: { status: "Valid" } });
    expect(vision).toEqual([{ type: "VISION_UPDATE", observation: { status: "Valid" } }]);
    expect(all).toEqual(["TELEMETRY_UPDATE", "VISION_UPDATE"]);

    offVision();
    offAll();
    // Closed one tick later, so a remount in the same commit keeps it.
    expect(ws.closed).toBe(false);
    vi.advanceTimersByTime(0);
    expect(ws.closed).toBe(true);
    expect(socket.getSnapshot().phase).toBe("idle");
  });

  it("keeps the connection across an unsubscribe and resubscribe in the same tick", () => {
    const socket = make();
    const off = socket.subscribe("VISION_UPDATE", () => {});
    off();
    const offAgain = socket.subscribe("VISION_UPDATE", () => {});
    vi.advanceTimersByTime(10);
    expect(MockWebSocket.instances).toHaveLength(1);
    expect(MockWebSocket.latest().closed).toBe(false);
    offAgain();
  });

  it("reconnects with backoff 1, 2, 4, 8, 15, 15 s while connections fail", () => {
    const socket = make();
    const off = socket.subscribe("VISION_UPDATE", () => {});
    const waits: number[] = [];
    for (let attempt = 0; attempt < 6; attempt++) {
      MockWebSocket.latest().fail();
      const snapshot = socket.getSnapshot();
      expect(snapshot.phase).toBe("waiting");
      const wait = snapshot.retryAt! - Date.now();
      waits.push(wait);
      const before = MockWebSocket.instances.length;
      vi.advanceTimersByTime(wait - 1);
      expect(MockWebSocket.instances).toHaveLength(before);
      vi.advanceTimersByTime(1);
      expect(MockWebSocket.instances).toHaveLength(before + 1);
    }
    expect(waits).toEqual([1000, 2000, 4000, 8000, 15000, 15000]);
    expect(live()).toHaveLength(1);
    off();
  });

  it("resets the backoff once a connection delivers a message, not merely on open", () => {
    const socket = make();
    const off = socket.subscribe("VISION_UPDATE", () => {});
    MockWebSocket.latest().fail();
    vi.advanceTimersByTime(1000);
    MockWebSocket.latest().fail();
    vi.advanceTimersByTime(2000);

    // Accepts, then drops without a word: still escalating.
    MockWebSocket.latest().open();
    MockWebSocket.latest().fail();
    expect(socket.getSnapshot().retryAt! - Date.now()).toBe(4000);
    vi.advanceTimersByTime(4000);

    // A working connection resets it.
    MockWebSocket.latest().open();
    MockWebSocket.latest().receive({ type: "TELEMETRY_UPDATE" });
    expect(socket.getSnapshot().failedAttempts).toBe(0);
    MockWebSocket.latest().fail();
    expect(socket.getSnapshot().retryAt! - Date.now()).toBe(1000);
    off();
  });

  it("is fresh only while open with a message in the last 3 s", () => {
    const socket = make();
    const off = socket.subscribe("VISION_UPDATE", () => {});
    const ws = MockWebSocket.latest();
    expect(socketFresh(socket.getSnapshot(), Date.now())).toBe(false);
    ws.open();
    expect(socketFresh(socket.getSnapshot(), Date.now())).toBe(false);
    ws.receive({ type: "TELEMETRY_UPDATE" });
    const at = Date.now();
    expect(socketFresh(socket.getSnapshot(), at + 3000)).toBe(true);
    expect(socketFresh(socket.getSnapshot(), at + 3001)).toBe(false);
    ws.fail();
    expect(socketFresh(socket.getSnapshot(), at)).toBe(false);
    off();
  });

  it("replaces a socket that stays silent for 10 s, open or handshaking", () => {
    const socket = make();
    const off = socket.subscribe("VISION_UPDATE", () => {});
    const stuck = MockWebSocket.latest();
    vi.advanceTimersByTime(SILENCE_TIMEOUT_MS);
    expect(stuck.closed).toBe(true);
    expect(socket.getSnapshot().phase).toBe("waiting");
    vi.advanceTimersByTime(1000);

    const quiet = MockWebSocket.latest();
    expect(quiet).not.toBe(stuck);
    quiet.open();
    quiet.receive({ type: "TELEMETRY_UPDATE" });
    vi.advanceTimersByTime(SILENCE_TIMEOUT_MS - 1);
    expect(quiet.closed).toBe(false);
    vi.advanceTimersByTime(1);
    expect(quiet.closed).toBe(true);
    // The silent socket had delivered a message, so the backoff starts over.
    expect(socket.getSnapshot().retryAt! - Date.now()).toBe(1000);
    off();
  });

  it("ignores events from a socket it has replaced", () => {
    const socket = make();
    const seen: string[] = [];
    const off = socket.subscribe(ANY_EVENT, (m) => seen.push(m.type));
    const old = MockWebSocket.latest();
    vi.advanceTimersByTime(SILENCE_TIMEOUT_MS);
    old.receive({ type: "VISION_UPDATE" });
    old.fail();
    expect(seen).toEqual([]);
    expect(socket.getSnapshot().failedAttempts).toBe(1);
    off();
  });

  it("does not dial when the daemon is unreachable from this page", () => {
    const socket = make(() => null);
    const off = socket.subscribe("VISION_UPDATE", () => {});
    expect(MockWebSocket.instances).toHaveLength(0);
    expect(socket.getSnapshot().phase).toBe("unavailable");
    vi.advanceTimersByTime(60_000);
    expect(MockWebSocket.instances).toHaveLength(0);
    off();
  });

  it("stops retrying once nobody listens", () => {
    const socket = make();
    const off = socket.subscribe("VISION_UPDATE", () => {});
    MockWebSocket.latest().fail();
    off();
    vi.advanceTimersByTime(60_000);
    expect(MockWebSocket.instances).toHaveLength(1);
    expect(socket.getSnapshot().phase).toBe("idle");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("counts malformed messages as liveness but dispatches only well-formed ones", () => {
    const socket = make();
    const seen: unknown[] = [];
    const off = socket.subscribe(ANY_EVENT, (m) => seen.push(m));
    const ws = MockWebSocket.latest();
    ws.open();
    ws.receive("not json");
    ws.receive({ no: "type" });
    ws.receive([1, 2]);
    expect(seen).toEqual([]);
    expect(socket.getSnapshot().lastMessageAt).toBe(Date.now());
    off();
  });

  it("keeps delivering to other handlers when one throws", () => {
    const socket = make();
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const seen: string[] = [];
    const offBad = socket.subscribe("VISION_UPDATE", () => {
      throw new Error("boom");
    });
    const offGood = socket.subscribe("VISION_UPDATE", (m) => seen.push(m.type));
    MockWebSocket.latest().open();
    MockWebSocket.latest().receive({ type: "VISION_UPDATE" });
    expect(seen).toEqual(["VISION_UPDATE"]);
    expect(error).toHaveBeenCalledTimes(1);
    offBad();
    offGood();
    error.mockRestore();
  });

  it("notifies snapshot listeners of phase changes", () => {
    const socket = make();
    const phases: string[] = [];
    const stop = socket.onSnapshot(() => phases.push(socket.getSnapshot().phase));
    const release = socket.acquire();
    MockWebSocket.latest().open();
    MockWebSocket.latest().fail();
    release();
    vi.advanceTimersByTime(0);
    stop();
    expect(phases).toEqual(["connecting", "open", "waiting", "idle"]);
  });
});

describe("useDaemonEvent", () => {
  function Listener({ socket, onVision }: { socket: DaemonSocket; onVision: (m: DaemonMessage) => void }) {
    // An inline handler: a new function every render, as the old useDaemonWS callers passed.
    useDaemonEvent("VISION_UPDATE", (m) => onVision(m), socket);
    return null;
  }

  it("keeps one socket across re-renders with new handlers and calls the latest one", () => {
    const socket = make();
    const first = vi.fn();
    const second = vi.fn();
    const view = render(createElement(Listener, { socket, onVision: first }));
    view.rerender(createElement(Listener, { socket, onVision: second }));
    view.rerender(createElement(Listener, { socket, onVision: second }));
    expect(MockWebSocket.instances).toHaveLength(1);

    act(() => {
      MockWebSocket.latest().open();
      MockWebSocket.latest().receive({ type: "VISION_UPDATE", n: 1 });
    });
    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledWith({ type: "VISION_UPDATE", n: 1 });

    view.unmount();
    act(() => {
      vi.advanceTimersByTime(0);
    });
    expect(MockWebSocket.latest().closed).toBe(true);
  });

  it("shares the socket between two mounted listeners", () => {
    const socket = make();
    const a = vi.fn();
    const b = vi.fn();
    const view = render(
      createElement("div", null, createElement(Listener, { socket, onVision: a }), createElement(Listener, { socket, onVision: b })),
    );
    expect(MockWebSocket.instances).toHaveLength(1);
    act(() => {
      MockWebSocket.latest().open();
      MockWebSocket.latest().receive({ type: "VISION_UPDATE" });
    });
    expect(a).toHaveBeenCalledTimes(1);
    expect(b).toHaveBeenCalledTimes(1);
    view.unmount();
  });
});
