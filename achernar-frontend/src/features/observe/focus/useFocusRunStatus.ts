import { useQuery } from "@tanstack/react-query";
import { achernarApi, type FocusRunResponse } from "@/api/achernar";
import { inFlightRecord } from "@/components/instrument/commandRecordModel";
import { env } from "@/env";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { selectedRelayDaemonId } from "@/lib/relaySession";
import { getHardwareTransport } from "@/lib/runtime";
import { telemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";

const PROBE_TIMEOUT_MS = 1500;
const RETRY_INTERVAL_MS = 30_000;
const SETTLED = new Set(["Idle", "Converged", "Failed", "Aborted"]);
const SWEEPING = new Set(["Initializing", "Sweeping", "Measuring", "Evaluating", "Moving", "Settling"]);

export const POSSIBLE_SWEEP = "A sweep may be running (focus status is blocked during sweeps)";
export const NO_FOCUS_HTTP = "Focus needs a direct HTTP connection to the daemon";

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
  if (!SETTLED.has(result.state) && !SWEEPING.has(result.state)) throw new Error("Unexpected focus status");
  return result;
}

type Phase = "unsupported" | "unconfigured" | "checking" | "unknown" | "ready" | "running";
interface FocusRunStatus {
  phase: Phase;
  reason?: string;
  result?: FocusRunResponse;
  startedAt?: number;
  key: readonly string[];
}

export function useFocusRunStatus(): FocusRunStatus {
  const status = useStatusStore((s) => s.data);
  const local = useCommandStore((s) => inFlightRecord(s, "focus.run", "focus"));
  const direct = focusDaemonReachable();
  const connected = status?.focuser?.connected === true;
  const key = ["focus-status", env.daemonApiBase, status?.daemon_id ?? "", status?.focuser?.connection_id ?? ""];
  const observedRun = status?.busy?.autofocus === true;
  const query = useQuery({
    queryKey: key,
    queryFn: ({ signal }) => probe(signal),
    enabled: direct && connected && !local && !observedRun,
    retry: false,
    refetchOnWindowFocus: true,
    refetchInterval: ({ state }) =>
      state.status === "error" || SWEEPING.has(state.data?.state ?? "") ? RETRY_INTERVAL_MS : false,
  });
  if (status && !connected) return { phase: "unconfigured", reason: "No focuser connected", key };
  if (!direct) return { phase: "unsupported", reason: NO_FOCUS_HTTP, key };
  if (local) return { phase: "running", startedAt: local.createdAt, key };
  if (!status) return { phase: "unknown", reason: "Hardware status unavailable", key };
  if (observedRun) return { phase: "running", key };
  if (query.isFetching) return { phase: "checking", reason: "Checking focus status…", key };
  if (query.isError || !query.data) return { phase: "unknown", reason: POSSIBLE_SWEEP, key };
  if (SWEEPING.has(query.data.state)) return { phase: "running", key };
  return { phase: "ready", result: query.data, key };
}
