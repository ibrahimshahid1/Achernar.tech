import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { achernarApi, type FocusRunResponse } from "@/api/achernar";
import { inFlightRecord } from "@/components/instrument/commandRecordModel";
import { env } from "@/env";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { selectedRelayDaemonId } from "@/lib/relaySession";
import { getHardwareTransport } from "@/lib/runtime";
import { telemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useFocusRunFeed } from "./focusRunFeed";
import { isActiveFocusState, isFocusState, parseFocusRun, type FocusRunSnapshot } from "./focusRunModel";

const PROBE_TIMEOUT_MS = 1500;
const RETRY_INTERVAL_MS = 30_000;

export const POSSIBLE_SWEEP = "A sweep may be running (focus status is blocked during sweeps)";
export const NO_FOCUS_HTTP = "Focus needs a direct HTTP connection to the daemon";
const FOCUS_FEED_UNAVAILABLE = "Autofocus telemetry unavailable";
const STALE_FOCUS_FEED = "Autofocus telemetry is stale";

export function focusDaemonReachable(): boolean {
  if (typeof window === "undefined" || selectedRelayDaemonId()) return false;
  return (
    telemetrySocketUrl({
      pageUrl: window.location.href,
      configuredUrl: env.daemonApiBase,
      directDaemon: getHardwareTransport() === "daemon" || env.enableBrowserDirectDaemon,
    }) !== null
  );
}

/**
 * Cancel a status request after 1.5 s. A scheduled retry never reuses the
 * blocked request. React Query can also cancel it when the rig/view changes.
 */
export async function withFocusTimeout<T>(
  signal: AbortSignal,
  timeoutMs: number,
  read: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const controller = new AbortController();
  const cancel = () => controller.abort();
  signal.addEventListener("abort", cancel, { once: true });
  const timer = setTimeout(cancel, timeoutMs);
  if (signal.aborted) cancel();
  try {
    return await read(controller.signal);
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", cancel);
  }
}

async function probe(signal: AbortSignal) {
  const result = await withFocusTimeout(signal, PROBE_TIMEOUT_MS, achernarApi.getFocusStatus);
  if (!isFocusState(result.state)) throw new Error("Unexpected focus status");
  // A revision signals the live protocol. Malformed live data must never unlock Start.
  if ("revision" in result && !parseFocusRun(result)) throw new Error("Invalid live focus status");
  return result;
}

type Phase = "unsupported" | "unconfigured" | "checking" | "unknown" | "ready" | "running";
interface FocusRunStatus {
  phase: Phase;
  reason?: string;
  result?: FocusRunResponse;
  run?: FocusRunSnapshot;
  stale?: boolean;
  liveProtocol?: boolean;
  httpReady?: boolean;
  relayHistory?: FocusRunSnapshot[];
  relay: boolean;
  startedAt?: number;
  key: readonly (string | number)[];
  rigKey: string;
}

export function useFocusRunStatus(): FocusRunStatus {
  const status = useStatusStore((s) => s.data);
  const lastRig = useStatusStore((s) => s.lastGood?.daemon_id ?? s.lastGood?.hardware_id ?? "");
  const focuserConnection = useStatusStore((s) => s.lastGood?.focuser?.connection_id ?? "");
  const local = useCommandStore((s) => inFlightRecord(s, "focus.run", "focus"));
  const direct = focusDaemonReachable();
  const relay = selectedRelayDaemonId();
  const connected = status?.focuser?.connected === true;
  const rigKey = relay ? `relay:${relay}` : `direct:${env.daemonApiBase}:${lastRig}`;
  const feed = useFocusRunFeed(rigKey, relay);
  const observedRun = status?.busy?.autofocus === true;
  const key = ["focus-status", rigKey, focuserConnection, feed.epoch];
  const query = useQuery({
    queryKey: key,
    queryFn: ({ signal }) => probe(signal),
    enabled: direct && connected && !local && (feed.epoch === 0 || feed.phase === "open"),
    retry: false,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
    refetchOnMount: "always",
    refetchOnWindowFocus: ({ state }) => state.status === "error" || !parseFocusRun(state.data),
    refetchInterval: ({ state }) =>
      state.status === "error" || (!feed.current && !parseFocusRun(state.data) && isActiveFocusState(state.data?.state ?? ""))
        ? RETRY_INTERVAL_MS
        : false,
  });

  const base = { key, rigKey, relay: relay !== null };
  const lastReported = parseFocusRun(query.data);
  const reported = !query.isError && !query.isPlaceholderData && !query.isFetching ? lastReported : null;
  const current = feed.current;
  const newest = current && (!reported || current.revision >= reported.revision) ? current : reported;
  const run = newest ?? feed.last ?? lastReported ?? undefined;
  if (run || feed.unavailable) {
    const unavailable = feed.phase !== "open" || run !== newest || feed.unavailable;
    const live = {
      ...base,
      run,
      liveProtocol: true,
      httpReady: !direct || reported !== null,
      relayHistory: feed.history,
      stale: Boolean(unavailable),
      startedAt: run?.startedAt ?? local?.createdAt,
    };
    if (unavailable) {
      return {
        ...live,
        phase: "unknown",
        reason: run ? STALE_FOCUS_FEED : FOCUS_FEED_UNAVAILABLE,
      };
    }
    if (run && isActiveFocusState(run.state)) return { ...live, phase: "running" };
    if (local) return { ...live, phase: "running", run: undefined };
    if (observedRun && direct) return { ...live, phase: "unknown", reason: "Waiting for autofocus to release the equipment" };
    if (direct && status && !connected) return { ...live, phase: "unconfigured", reason: "No focuser connected" };
    return { ...live, phase: "ready", result: run };
  }

  if (relay) return { ...base, phase: "unknown", reason: FOCUS_FEED_UNAVAILABLE };
  if (status && !connected) return { ...base, phase: "unconfigured", reason: "No focuser connected" };
  if (!direct) return { ...base, phase: "unsupported", reason: NO_FOCUS_HTTP };
  if (local) return { ...base, phase: "running", startedAt: local.createdAt };
  if (!status) return { ...base, phase: "unknown", reason: "Hardware status unavailable" };
  if (observedRun) return { ...base, phase: "running" };
  if (query.isFetching) return { ...base, phase: "checking", reason: "Checking focus status…" };
  if (query.isError || query.isPlaceholderData || !query.data) return { ...base, phase: "unknown", reason: POSSIBLE_SWEEP };
  if (isActiveFocusState(query.data.state)) return { ...base, phase: "running" };
  return { ...base, phase: "ready", result: query.data };
}
