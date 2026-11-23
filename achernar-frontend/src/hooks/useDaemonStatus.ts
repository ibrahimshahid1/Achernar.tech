import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo } from "react";
import { acquireStatusPump, refetchStatus, useStatusStore } from "../lib/telemetry/statusStore";
import { getHardwareTransport } from "../lib/runtime";
import type { EquipmentState } from "../types/achernar";

// The freshness gate (plan 4.6), unchanged; it lives beside statusStore.
export { freshEquipmentStatus } from "../lib/telemetry/freshness";

export interface DaemonStatus {
    /** Fresh status only; undefined when stale, failed or not yet fetched. */
    data: EquipmentState | undefined;
    /** The last status this transport returned, kept through failed or late polls. */
    lastKnown: EquipmentState | undefined;
    online: boolean;
    isLoading: boolean;
    isFetching: boolean;
    isError: boolean;
    error: Error | null;
    dataUpdatedAt: number;
    refetch: () => Promise<unknown>;
}

/**
 * Daemon status, from the app's one shared 1 Hz poll and clock
 * (lib/telemetry/statusStore). However many components call this, there is
 * one request a second and one timer.
 */
export function useDaemonStatus(): DaemonStatus {
    const client = useQueryClient();
    const transport = getHardwareTransport();
    useEffect(() => acquireStatusPump(client, transport), [client, transport]);
    const state = useStatusStore();
    // `lastKnown` is the last status this transport returned, kept through
    // failed or late polls. Only the abort paths read it (D19): they must not
    // depend on the poll succeeding.
    return useMemo(() => ({
        data: state.data,
        lastKnown: state.lastGood,
        online: state.data !== undefined,
        isLoading: state.loading,
        isFetching: state.fetching,
        isError: state.failed,
        error: state.error,
        dataUpdatedAt: state.fetchedAt,
        refetch: refetchStatus,
    }), [state]);
}
