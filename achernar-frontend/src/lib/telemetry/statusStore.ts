/*
 * The daemon status store (redesign plan 4.6, 7.3, D12).
 *
 * One 1 Hz poll of equipment.status and one 1 s clock for the whole app,
 * published to a zustand store. Before this, every useDaemonStatus() call
 * made its own query observer with its own refetch interval and its own
 * timer, so N mounted components meant N timers, each able to fire a fetch.
 *
 * - The poll is one react-query QueryObserver on the app's QueryClient
 *   (same key and options as before, so the cache entry is unchanged). It is
 *   ref-counted: the first acquirer starts it and the last release stops it
 *   one tick later, so StrictMode's mount-unmount-mount and a route change
 *   that swaps consumers do not restart it.
 * - `data` is fresh only, through freshEquipmentStatus (unchanged). `lastGood`
 *   is the last successful snapshot, for meta text ("last 12 450 steps · 6 s
 *   ago") only: never a value slot, never a command input or verification.
 * - Snapshots replace, never merge: each response is the daemon's whole
 *   state, so a device that disconnects is shown as the daemon reports it
 *   now, never with its last name or reading.
 */

import { QueryObserver, type QueryClient, type QueryObserverResult } from "@tanstack/react-query";
import { useEffect } from "react";
import { create } from "zustand";
import { achernarApi } from "@/api/achernar";
import { selectedRelayDaemonId } from "@/lib/relaySession";
import { freshEquipmentStatus } from "./freshness";
import { getHardwareTransport, type HardwareTransport } from "@/lib/runtime";
import type { EquipmentState } from "@/types/achernar";

export const STATUS_POLL_MS = 1000;
export const CLOCK_TICK_MS = 1000;

export interface StatusState {
  transport: HardwareTransport;
  /** Fresh only (freshEquipmentStatus): undefined when stale, failed, relay-stale or never fetched. */
  data: EquipmentState | undefined;
  /** The last successful snapshot. Display-only meta, never a value slot or a command input. */
  lastGood: EquipmentState | undefined;
  /** When lastGood arrived (react-query dataUpdatedAt), ms; 0 before the first success. */
  fetchedAt: number;
  /** The latest poll failed. */
  failed: boolean;
  error: Error | null;
  /** Nothing has answered yet. */
  loading: boolean;
  /** A request is in flight. */
  fetching: boolean;
  /** The shared clock, ms. Ticks once a second while anything holds it. */
  now: number;
}

type PollResult = Pick<QueryObserverResult<EquipmentState, Error>, "data" | "dataUpdatedAt" | "isError" | "error" | "isLoading" | "isFetching">;

/** The store fields a poll result and a clock reading decide. Pure. */
export function deriveStatus(result: PollResult, now: number): Omit<StatusState, "transport" | "now"> {
  const failed = result.isError;
  return {
    data: freshEquipmentStatus(result.data, failed, result.dataUpdatedAt, now),
    lastGood: result.data,
    fetchedAt: result.dataUpdatedAt,
    failed,
    error: result.error ?? null,
    loading: result.isLoading,
    fetching: result.isFetching,
  };
}

export const useStatusStore = create<StatusState>(() => ({
  transport: getHardwareTransport(),
  data: undefined,
  lastGood: undefined,
  fetchedAt: 0,
  failed: false,
  error: null,
  // Until the poll's first result, a consumer is "checking", as useQuery was.
  loading: true,
  fetching: false,
  now: Date.now(),
}));

interface StatusRequestStats {
  scope: string;
  lastSuccessAt: number | null;
  durations: readonly number[];
  lastError: Error | null;
}

export const useStatusRequestStats = create<StatusRequestStats>(() => ({
  scope: "",
  lastSuccessAt: null,
  durations: [],
  lastError: null,
}));

export function statusRequestScope(transport: HardwareTransport) {
  return transport === "daemon" ? transport : `relay:${selectedRelayDaemonId() ?? ""}`;
}

async function timedStatus(transport: HardwareTransport): Promise<EquipmentState> {
  const scope = statusRequestScope(transport);
  const started = performance.now();
  try {
    const status = await achernarApi.getStatus();
    if (status.daemon_connected !== false && !status.telemetry_stale) {
      const duration = performance.now() - started;
      useStatusRequestStats.setState((previous) => ({
        scope,
        lastSuccessAt: Date.now(),
        durations: previous.scope === scope ? [...previous.durations.slice(-59), duration] : [duration],
        lastError: previous.scope === scope ? previous.lastError : null,
      }));
    }
    return status;
  } catch (failure) {
    const lastError = failure instanceof Error ? failure : new Error(String(failure));
    useStatusRequestStats.setState((previous) => previous.scope === scope
      ? { lastError }
      : { scope, lastError, durations: [], lastSuccessAt: null });
    throw failure;
  }
}

/** The query the poll observes: the same key and options useDaemonStatus used. */
export function statusQueryOptions(transport: HardwareTransport) {
  return {
    queryKey: ["daemon", "status", transport] as const,
    queryFn: () => timedStatus(transport),
    refetchInterval: STATUS_POLL_MS,
    staleTime: 0,
    retry: false,
    refetchOnMount: "always" as const,
    refetchIntervalInBackground: true,
  };
}

// ── The clock ────────────────────────────────────────────────────────────

let clockRefs = 0;
let clockTimer: ReturnType<typeof setInterval> | null = null;
let lastResult: PollResult | null = null;

function tick() {
  const now = Date.now();
  // Re-derive freshness: a hung request ages out on the clock, not on a response.
  useStatusStore.setState(lastResult && pump ? { now, ...deriveStatus(lastResult, now) } : { now });
}

/** Hold the shared 1 s clock. Returns the release. */
export function acquireClock(): () => void {
  clockRefs += 1;
  if (clockTimer === null) {
    tick();
    clockTimer = setInterval(tick, CLOCK_TICK_MS);
  }
  let released = false;
  return () => {
    if (released) return;
    released = true;
    clockRefs -= 1;
    if (clockRefs === 0 && clockTimer !== null) {
      clearInterval(clockTimer);
      clockTimer = null;
    }
  };
}

// ── The poll ─────────────────────────────────────────────────────────────

interface Pump {
  client: QueryClient;
  transport: HardwareTransport;
  observer: QueryObserver<EquipmentState, Error, EquipmentState, EquipmentState, readonly ["daemon", "status", HardwareTransport]>;
  unsubscribe: () => void;
  releaseClock: () => void;
}

let pump: Pump | null = null;
let pumpRefs = 0;
let stopTimer: ReturnType<typeof setTimeout> | null = null;

function publish(result: PollResult, transport: HardwareTransport) {
  lastResult = result;
  const now = Date.now();
  useStatusStore.setState({ transport, now, ...deriveStatus(result, now) });
}

function startPump(client: QueryClient, transport: HardwareTransport) {
  const observer = new QueryObserver(client, statusQueryOptions(transport));
  // Subscribing starts the fetch (refetchOnMount "always") and the interval.
  const unsubscribe = observer.subscribe((result) => publish(result, transport));
  pump = { client, transport, observer, unsubscribe, releaseClock: acquireClock() };
  publish(observer.getCurrentResult(), transport);
}

function stopPump() {
  if (!pump) return;
  const stopped = pump;
  pump = null;
  stopped.unsubscribe();
  stopped.releaseClock();
  // Nothing refreshes `data` while stopped, so it must not outlive the poll:
  // the next consumer's first render would otherwise show an old status as live.
  useStatusStore.setState({ data: undefined, fetching: false, now: Date.now() });
}

/**
 * Hold the status poll. The first holder starts it, the last release stops
 * it. One QueryClient per app is assumed: a different client or transport
 * restarts the poll on that client and key. Returns the release.
 */
export function acquireStatusPump(client: QueryClient, transport: HardwareTransport = getHardwareTransport()): () => void {
  pumpRefs += 1;
  if (stopTimer !== null) {
    clearTimeout(stopTimer);
    stopTimer = null;
  }
  if (pump && (pump.client !== client || pump.transport !== transport)) stopPump();
  if (!pump) startPump(client, transport);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    pumpRefs -= 1;
    if (pumpRefs > 0) return;
    stopTimer = setTimeout(() => {
      stopTimer = null;
      if (pumpRefs === 0) stopPump();
    }, 0);
  };
}

/** Poll now (after a command), on the shared observer. Resolves undefined when nothing is polling. */
export function refetchStatus(): Promise<QueryObserverResult<EquipmentState, Error> | undefined> {
  return pump ? pump.observer.refetch() : Promise.resolve(undefined);
}

/** The shared clock, for "n s ago" and freshness checks outside the status poll. */
export function useNow(): number {
  useEffect(() => acquireClock(), []);
  return useStatusStore((state) => state.now);
}
