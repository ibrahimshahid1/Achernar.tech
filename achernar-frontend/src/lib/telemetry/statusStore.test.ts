// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render } from "@testing-library/react";
import { createElement, StrictMode, type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useDaemonStatus, type DaemonStatus } from "@/hooks/useDaemonStatus";
import type { EquipmentState } from "@/types/achernar";
import { acquireClock, acquireStatusPump, refetchStatus, useStatusStore } from "./statusStore";

const api = vi.hoisted(() => ({ getStatus: vi.fn<() => Promise<EquipmentState>>() }));
vi.mock("@/api/achernar", () => ({ achernarApi: api }));

const canon: EquipmentState = {
  connected: true,
  camera: { name: "Canon", connected: true, cooling: false, temperature: 12.5, status: "streaming", streaming: true },
  mount: { name: "EQ6", connected: true, ra: 5.5, dec: -5.4, tracking: true, parked: false } as EquipmentState["mount"],
};

let releases: Array<() => void> = [];
let client: QueryClient;
const hold = (release: () => void) => releases.push(release);
const flush = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
const state = () => useStatusStore.getState();

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(1_000_000);
  api.getStatus.mockReset();
  // No garbage-collection timers, so timer counts show only the poll and the clock.
  client = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity } } });
  useStatusStore.setState({ data: undefined, lastGood: undefined, fetchedAt: 0, failed: false, error: null, loading: true, fetching: false });
});

afterEach(async () => {
  releases.forEach((release) => release());
  releases = [];
  await flush();
  client.clear();
  vi.useRealTimers();
});

describe("one poll and one clock", () => {
  it("polls once a second however many hold it", async () => {
    api.getStatus.mockResolvedValue(canon);
    hold(acquireStatusPump(client, "daemon"));
    hold(acquireStatusPump(client, "daemon"));
    await flush();
    expect(api.getStatus).toHaveBeenCalledTimes(1);
    // A holder mounting mid-second adds no fetch on mount and no offset interval of its own.
    await flush(500);
    hold(acquireStatusPump(client, "daemon"));
    await flush(2500);
    expect(api.getStatus).toHaveBeenCalledTimes(4);
    // The poll's interval and the clock's, nothing per holder.
    expect(vi.getTimerCount()).toBe(2);
  });

  it("stops polling and ticking one tick after the last release", async () => {
    api.getStatus.mockResolvedValue(canon);
    const a = acquireStatusPump(client, "daemon");
    const b = acquireStatusPump(client, "daemon");
    await flush();
    a();
    await flush(2000);
    expect(api.getStatus).toHaveBeenCalledTimes(3);
    b();
    // A holder arriving in the same tick keeps the same poll: no restart, no extra fetch.
    const c = acquireStatusPump(client, "daemon");
    await flush();
    expect(api.getStatus).toHaveBeenCalledTimes(3);
    c();
    await flush();
    await flush(5000);
    expect(api.getStatus).toHaveBeenCalledTimes(3);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("shares one 1 s clock between every holder", async () => {
    const releaseA = acquireClock();
    const releaseB = acquireClock();
    expect(vi.getTimerCount()).toBe(1);
    await flush(2500);
    expect(state().now).toBe(1_002_000);
    releaseA();
    releaseA();
    expect(vi.getTimerCount()).toBe(1);
    releaseB();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("restarts on the other transport's query key", async () => {
    api.getStatus.mockResolvedValue(canon);
    hold(acquireStatusPump(client, "django"));
    await flush();
    hold(acquireStatusPump(client, "daemon"));
    await flush();
    expect(state().transport).toBe("daemon");
    expect(client.getQueryCache().find({ queryKey: ["daemon", "status", "daemon"] })).toBeDefined();
    expect(api.getStatus).toHaveBeenCalledTimes(2);
  });

  it("refetches on the shared observer, and does nothing without a poll", async () => {
    api.getStatus.mockResolvedValue(canon);
    await expect(refetchStatus()).resolves.toBeUndefined();
    expect(api.getStatus).not.toHaveBeenCalled();
    hold(acquireStatusPump(client, "daemon"));
    await flush();
    const result = refetchStatus();
    await flush();
    await expect(result).resolves.toMatchObject({ data: canon });
    expect(api.getStatus).toHaveBeenCalledTimes(2);
  });
});

describe("freshness (freshEquipmentStatus, unchanged)", () => {
  it("publishes a fresh status and keeps lastGood through a failure", async () => {
    api.getStatus.mockResolvedValueOnce(canon).mockRejectedValueOnce(new Error("relay down")).mockResolvedValue({ ...canon, connected: false });
    hold(acquireStatusPump(client, "daemon"));
    await flush();
    expect(state()).toMatchObject({ data: canon, lastGood: canon, failed: false, loading: false, fetchedAt: 1_000_000 });

    await flush(1000);
    expect(state().data).toBeUndefined();
    expect(state().lastGood).toBe(canon);
    expect(state().failed).toBe(true);
    expect(state().error?.message).toBe("relay down");

    await flush(1000);
    expect(state().data).toMatchObject({ connected: false });
    expect(state().failed).toBe(false);
  });

  it("ages a status out on the clock when the next request hangs", async () => {
    api.getStatus.mockResolvedValueOnce(canon).mockReturnValue(new Promise<EquipmentState>(() => {}));
    hold(acquireStatusPump(client, "daemon"));
    await flush();
    await flush(4000);
    expect(state().data).toBe(canon);
    await flush(1000);
    expect(state().data).toBeUndefined();
    expect(state().lastGood).toBe(canon);
    // Deduplicated: a hung request is not stacked once a second.
    expect(api.getStatus).toHaveBeenCalledTimes(2);
  });

  it("hides relay-stale and daemon-disconnected snapshots", async () => {
    api.getStatus.mockResolvedValueOnce({ ...canon, telemetry_stale: true }).mockResolvedValue({ ...canon, daemon_connected: false });
    hold(acquireStatusPump(client, "django"));
    await flush();
    expect(state().data).toBeUndefined();
    expect(state().lastGood?.telemetry_stale).toBe(true);
    await flush(1000);
    expect(state().data).toBeUndefined();
  });
});

// Ported from stores/telemetryStore.test.ts (deleted in M3): telemetry is a
// full snapshot, not a patch. The status poll is now the only status source.
describe("snapshots replace, never merge", () => {
  it("shows a camera that reports connected:false as it reports now, not with its last name", async () => {
    const disconnected: EquipmentState = {
      connected: false,
      camera: { name: "Old Canon", connected: false, cooling: false, temperature: null },
    };
    api.getStatus.mockResolvedValueOnce(canon).mockResolvedValue(disconnected);
    hold(acquireStatusPump(client, "daemon"));
    await flush();
    expect(state().data?.camera?.name).toBe("Canon");
    await flush(1000);
    expect(state().data).toEqual(disconnected);
    expect(state().data?.camera).toEqual({ name: "Old Canon", connected: false, cooling: false, temperature: null });
    // The mount the previous snapshot had is absent, not carried over.
    expect(state().data && "mount" in state().data!).toBe(false);
    expect(state().data?.connected).toBe(false);
  });

  it("clears every live value when the daemon disconnects, and when the poll stops", async () => {
    api.getStatus.mockResolvedValueOnce(canon).mockRejectedValue(new Error("daemon unreachable"));
    const release = acquireStatusPump(client, "daemon");
    await flush();
    expect(state().data).toBe(canon);
    await flush(1000);
    expect(state().data).toBeUndefined();

    api.getStatus.mockResolvedValue(canon);
    await flush(1000);
    expect(state().data).toBe(canon);
    release();
    await flush();
    // Nothing refreshes it while stopped, so the next consumer must not see it as live.
    expect(state().data).toBeUndefined();
    expect(state().lastGood).toBe(canon);
  });
});

describe("useDaemonStatus adapter", () => {
  let renders: Record<string, DaemonStatus> = {};
  function Probe({ id }: { id: string }) {
    renders[id] = useDaemonStatus();
    return null;
  }
  const tree = (...children: ReactNode[]) =>
    createElement(StrictMode, null, createElement(QueryClientProvider, { client }, ...children));

  beforeEach(() => {
    renders = {};
  });

  it("serves every component from one poll, StrictMode included", async () => {
    api.getStatus.mockResolvedValue(canon);
    const view = render(tree(createElement(Probe, { id: "nav", key: "nav" }), createElement(Probe, { id: "console", key: "console" }), createElement(Probe, { id: "camera", key: "camera" })));
    expect(renders.nav.isLoading).toBe(true);
    expect(renders.nav.online).toBe(false);
    await act(() => flush());
    await act(() => flush(2000));
    expect(api.getStatus).toHaveBeenCalledTimes(3);
    for (const id of ["nav", "console", "camera"]) {
      expect(renders[id]).toMatchObject({ data: canon, lastKnown: canon, online: true, isError: false, isLoading: false, dataUpdatedAt: 1_002_000 });
      expect(renders[id].refetch).toBe(refetchStatus);
    }
    view.unmount();
    await act(() => flush());
    await act(() => flush(3000));
    expect(api.getStatus).toHaveBeenCalledTimes(3);
  });

  it("goes offline but keeps lastKnown when the poll fails", async () => {
    api.getStatus.mockResolvedValueOnce(canon).mockRejectedValue(new Error("Local daemon is not reachable from Django."));
    const view = render(tree(createElement(Probe, { id: "nav" })));
    await act(() => flush());
    expect(renders.nav.online).toBe(true);
    await act(() => flush(1000));
    expect(renders.nav).toMatchObject({ data: undefined, lastKnown: canon, online: false, isError: true });
    expect(renders.nav.error?.message).toBe("Local daemon is not reachable from Django.");
    view.unmount();
  });
});
