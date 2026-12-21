/*
 * The capability context for the current render (plan 7.3): fresh status,
 * transport, the daemon's command registry, in-flight commands, the
 * reconnect-required refusal and preferences, built with
 * `buildCapabilityContext`. Components pass the camera descriptor when they
 * have one (Observe); the shell's Stop button needs none.
 */

import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { commandRegistry, type CameraDescriptor, type DriverCapabilityReport } from "../api/achernar";
import { buildCapabilityContext, currentCommandTransport, type CapabilityContext, type InFlightCommand } from "./capabilities";
import { isTerminal, useCommandStore } from "./commands/lifecycle";
import { activeReconnectRejection, useReconnectStore } from "./commands/reconnect";
import { useStatusStore } from "./telemetry/statusStore";
import { relayInterlockApplies, useRelayControl } from "./relaySession";

export interface CapabilityExtras {
  camera?: CameraDescriptor | null;
  drivers?: DriverCapabilityReport | null;
}

/** The daemon's `GET /commands`, direct transport only (the relay does not serve it). */
export function useDaemonCommandRegistry(enabled: boolean) {
  const query = useQuery({
    queryKey: ["daemon", "commands"],
    queryFn: () => commandRegistry(),
    enabled,
    staleTime: Infinity,
    retry: false,
    refetchOnWindowFocus: false,
  });
  return enabled ? query.data ?? null : null;
}

export function useCapabilityContext(extras: CapabilityExtras = {}): CapabilityContext {
  const status = useStatusStore((s) => s.data);
  const linkStale = useStatusStore((s) => s.data === undefined && s.lastGood !== undefined && !s.failed);
  const transport = currentCommandTransport();
  const controlEnabled = useRelayControl((s) => s.enabled) || !relayInterlockApplies();
  const commands = useDaemonCommandRegistry(transport === "direct");
  const records = useCommandStore((s) => s.records);
  const order = useCommandStore((s) => s.order);
  const rejection = useReconnectStore((s) => s.rejection);

  const inFlight = useMemo<InFlightCommand[]>(() => {
    const list: InFlightCommand[] = [];
    for (const id of order) {
      const record = records[id];
      if (record && !isTerminal(record.state)) list.push({ action: record.action, target: record.target });
    }
    return list;
  }, [records, order]);

  const currentConnection = status ? (status.camera?.connection_id ?? null) : undefined;
  const reconnectRequiredFor = activeReconnectRejection(rejection, currentConnection)?.connectionId ?? null;

  return useMemo(
    () => buildCapabilityContext({
      status,
      linkStale,
      camera: extras.camera ?? null,
      drivers: extras.drivers ?? null,
      transport,
      preferences: { controlEnabled },
      commands,
      inFlight,
      reconnectRequiredFor,
    }),
    [status, linkStale, extras.camera, extras.drivers, transport, controlEnabled, commands, inFlight, reconnectRequiredFor],
  );
}
