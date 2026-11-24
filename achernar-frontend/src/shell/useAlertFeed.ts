/*
 * Mounted once, by the AppShell: on every tick of the shared clock it
 * advances the session facts and feeds `useAlertStore` (plan 4.7). The
 * shell also holds the vision feed while measurements are reachable from
 * this page, so "Measurement stale" and the status bar's measurement age
 * have something to read.
 */

import { useEffect, useRef, useState } from "react";
import { useAlertStore } from "@/lib/alerts";
import { actionRegistry } from "@/lib/commands/registry";
import { commandStore } from "@/lib/commands/lifecycle";
import { activeReconnectRejection, useReconnectStore } from "@/lib/commands/reconnect";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { usePreviewStats } from "@/lib/preview/stats";
import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { acquireVisionFeed, useVisionFeedStore } from "@/lib/telemetry/visionObservation";
import { buildAlertInputs, trackSession, useSessionFacts } from "./alertFeed";

/** Resolved once per page: the URL depends on the page origin and the build. */
let measurementsUrl: string | null | undefined;
export function measurementsSocketUrl(): string | null {
  if (measurementsUrl === undefined) measurementsUrl = defaultTelemetrySocketUrl();
  return measurementsUrl;
}

const actionLabel = (action: string) => actionRegistry.get(action)?.label;

export function useAlertFeed(): void {
  const now = useStatusStore((s) => s.now);
  const [mountedAt] = useState(() => Date.now());
  const feedSince = useRef<number | null>(null);
  const url = measurementsSocketUrl();

  useEffect(() => {
    if (url === null) return;
    feedSince.current = Date.now();
    return acquireVisionFeed();
  }, [url]);

  useEffect(() => {
    const status = useStatusStore.getState();
    const prev = useSessionFacts.getState().facts;
    const facts = trackSession(prev, { data: status.data, fetchedAt: status.fetchedAt }, now);
    if (facts !== prev) useSessionFacts.setState({ facts });

    const commands = commandStore.getState();
    const records = commands.order.map((id) => commands.records[id]).filter((r) => r !== undefined);
    const currentConnection = status.data ? (status.data.camera?.connection_id ?? null) : undefined;
    const since = mountedAt;

    useAlertStore.getState().update(buildAlertInputs({
      data: status.data,
      preview: usePreviewStats.getState(),
      measurementsUrl: url,
      feedSince: feedSince.current,
      lastObservationAt: useVisionFeedStore.getState().receivedAt,
      reconnect: activeReconnectRejection(useReconnectStore.getState().rejection, currentConnection),
      records,
      actionLabel,
      captures: useSessionCaptures.getState().captures.filter((c) => c.at >= since),
    }, facts, now));
  }, [now, url, mountedAt]);
}
