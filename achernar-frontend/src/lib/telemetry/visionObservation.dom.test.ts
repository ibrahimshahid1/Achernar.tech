// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useFocusRun } from "@/hooks/useFocusRun";
import { daemonSocket, useDaemonSocketState } from "./daemonSocket";
import { useVisionFeed, useVisionFeedStore, useVisionObservation } from "./visionObservation";
import { daemonObservation, FIXTURE_TIMESTAMP } from "./visionObservation.fixtures";

/*
 * End to end through the app's singleton socket. jsdom's page is
 * http://localhost:3000 and env.daemonWsUrl defaults to ws://localhost:3030,
 * so the loopback rule selects the socket.
 */

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  closed = false;
  readonly url: string;
  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }
  close() {
    this.closed = true;
  }
  send(message: object) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }
}

const socket = () => MockWebSocket.instances.at(-1)!;

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(Date.parse(FIXTURE_TIMESTAMP));
  MockWebSocket.instances = [];
  vi.stubGlobal("WebSocket", MockWebSocket);
  useVisionFeedStore.setState({ latest: null, receivedAt: null });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("vision feed over the shared socket", () => {
  it("serves a fresh observation, then null after 3 s while keeping the last one as meta", () => {
    const feed = renderHook(() => useVisionFeed());
    const slot = renderHook(() => useVisionObservation());
    expect(MockWebSocket.instances).toHaveLength(1);
    expect(socket().url).toBe("ws://localhost:3030/ws/telemetry");
    expect(feed.result.current.observation).toBeNull();

    act(() => {
      socket().onopen?.();
      socket().send({ type: "VISION_UPDATE", observation: daemonObservation("Valid") });
    });
    expect(feed.result.current.observation?.hfrPx).toBe(2.1);
    expect(slot.result.current?.hfrPx).toBe(2.1);

    // Judged on the shared 1 s clock: still fresh at its 3 s tick, stale at the next.
    act(() => {
      socket().send({ type: "TELEMETRY_UPDATE", payload: {} });
      vi.advanceTimersByTime(3000);
    });
    expect(slot.result.current?.hfrPx).toBe(2.1);
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(feed.result.current.observation).toBeNull();
    expect(slot.result.current).toBeNull();
    expect(feed.result.current.last?.hfrPx).toBe(2.1);
    expect(feed.result.current.ageMs).toBe(4000);

    feed.unmount();
    slot.unmount();
    act(() => {
      vi.advanceTimersByTime(0);
    });
    expect(socket().closed).toBe(true);
    expect(daemonSocket.getSnapshot().phase).toBe("idle");
  });

  it("drives useFocusRun and the socket state from the same connection", () => {
    const focus = renderHook(() => useFocusRun());
    const state = renderHook(() => useDaemonSocketState());
    expect(MockWebSocket.instances).toHaveLength(1);
    expect(state.result.current.phase).toBe("connecting");
    act(() => {
      socket().onopen?.();
      socket().send({ type: "FOCUS_RUN_STARTED", run_id: "r1", method: "vcurve" });
      socket().send({ type: "FOCUS_SAMPLE_CAPTURED", run_id: "r1", position: 1000, hfr: 2.5, star_count: 20 });
    });
    expect(state.result.current.phase).toBe("open");
    expect(focus.result.current).toMatchObject({ runId: "r1", state: "running", samples: [{ position: 1000, hfr: 2.5, starCount: 20 }] });
    focus.unmount();
    state.unmount();
    act(() => {
      vi.advanceTimersByTime(0);
    });
  });
});
