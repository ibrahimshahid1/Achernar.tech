import { useEffect, useState } from "react";
import { env } from "@/env";
import {
  ANY_EVENT,
  createDaemonSocket,
  daemonSocket,
  defaultTelemetrySocketUrl,
  telemetrySocketUrl,
  type DaemonMessage,
  type SocketPhase,
} from "@/lib/telemetry/daemonSocket";
import { isTerminalFocusState, parseFocusHistory, parseFocusRun, type FocusRunSnapshot } from "./focusRunModel";

const RUN_EVENTS = new Set([
  "FOCUS_RUN_STARTED",
  "FOCUS_RUN_STATE_CHANGED",
  "FOCUS_SAMPLE_CAPTURED",
  "FOCUS_RUN_CONVERGED",
  "FOCUS_RUN_FAILED",
]);

export function focusRelayUrl(rig: string): string | null {
  if (typeof window === "undefined" || !/^(?:[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})$/i.test(rig))
    return null;
  const url = telemetrySocketUrl({ pageUrl: window.location.href, configuredUrl: env.cloudWsUrl, directDaemon: true });
  if (!url) return null;
  const ws = new URL(url);
  ws.pathname = ws.pathname.replace(/\/$/, "") + "/focus/" + rig.toLowerCase() + "/";
  ws.search = "";
  return ws.toString();
}

interface RunFeed {
  scope: string;
  phase: SocketPhase;
  epoch: number;
  current?: FocusRunSnapshot;
  last?: FocusRunSnapshot;
  history?: FocusRunSnapshot[];
  unavailable?: boolean;
}

const EMPTY_FEED: RunFeed = { scope: "", phase: "idle", epoch: 0 };

export function useFocusRunFeed(scope: string, selectedRig: string | null): RunFeed {
  const [feed, update] = useState(EMPTY_FEED);

  useEffect(() => {
    const relay = selectedRig ? focusRelayUrl(selectedRig) : null;
    if (selectedRig ? !relay : !defaultTelemetrySocketUrl()) return;
    const socket = relay
      ? createDaemonSocket({ resolveUrl: () => relay, silenceTimeoutMs: 25_000 })
      : daemonSocket;
    const scoped = (mutate: (previous: RunFeed) => RunFeed) =>
      update((previous) => mutate(previous.scope === scope ? previous : { ...EMPTY_FEED, scope }));

    const onPhase = () => {
      const phase = socket.getSnapshot().phase;
      scoped((previous) => {
        if (previous.phase === phase) return previous;
        if (previous.phase === "open") {
          return { ...previous, phase, epoch: previous.epoch + 1, current: undefined, history: undefined };
        }
        return { ...previous, phase };
      });
    };

    const onMessage = (message: DaemonMessage) => {
      if (relay && message.type === "FOCUS_UNAVAILABLE") {
        scoped((previous) => ({
          ...previous,
          current: undefined,
          history: undefined,
          unavailable: true,
        }));
        return;
      }
      const snapshot = relay && message.type === "FOCUS_SNAPSHOT";
      if (!snapshot && !RUN_EVENTS.has(message.type)) return;
      const run = parseFocusRun(snapshot ? message.status : message.run);
      if (!run || (!snapshot && message.run_id !== run.run_id)) return;
      scoped((previous) => {
        const current = previous.current;
        const newest = current && current.revision >= run.revision ? current : run;
        let history = snapshot ? parseFocusHistory(message.history) : previous.history;
        if (relay && newest.run_id && isTerminalFocusState(newest.state) &&
          !history?.some((item) => item.run_id === newest.run_id)) {
          history = [...(history ?? []), newest].slice(-10);
        }
        if (!snapshot && newest === current && history === previous.history && !previous.unavailable) return previous;
        return { ...previous, current: newest, last: newest, history, unavailable: false };
      });
    };

    const unwatch = socket.onSnapshot(onPhase);
    const unsubscribe = socket.subscribe(ANY_EVENT, onMessage);
    onPhase();
    return () => {
      unwatch();
      unsubscribe();
    };
  }, [scope, selectedRig]);

  return feed.scope === scope ? feed : EMPTY_FEED;
}
