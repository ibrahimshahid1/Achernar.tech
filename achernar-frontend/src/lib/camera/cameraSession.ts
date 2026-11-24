/*
 * The connected camera as Observe sees it (plan 6.1.4, 6.1.12, 6.1.13).
 *
 * - `useCameraDescriptor`: `GET /camera` for the camera fresh status shows
 *   connected, keyed by `connection_id` (docs/camera-control-api.md). A
 *   descriptor for another connection is discarded. While connected without
 *   a usable descriptor it retries at 750 ms, then every 1 s (today's cadence,
 *   CameraControls.tsx:112-122); a `409 camera_busy` reads "Controls busy:
 *   camera in use" and keeps that cadence.
 * - `rereadControls`: `camera.parameters`, merged into the cached descriptor
 *   with its read time, for "Read from camera 12 s ago · [Re-read]". Never
 *   during an exposure (the daemon would answer 409 camera_busy).
 * - `useSelectedFormat`: the live-view format choice, per connection. The
 *   default is today's rule: the active format while streaming, else the
 *   first live-view format, else the first format.
 * - `startLiveView` / `stopLiveView`: through the command runner, so the
 *   Camera tab and the viewport's [Start live view] share one lifecycle
 *   record and one duplicate block.
 */

import { useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query";
import { useCallback } from "react";
import { create } from "zustand";
import { achernarApi, usesDjangoRelay, type CameraDescriptor, type CamFormat, type CamParam, type DriverCapabilityReport } from "../../api/achernar";
import type { EquipmentState } from "../../types/achernar";
import { runAction, type RunHandle } from "../commands/runner";
import { usePreviewStats } from "../preview/stats";
import { useStatusStore } from "../telemetry/statusStore";

export const DESCRIPTOR_FIRST_RETRY_MS = 750;
export const DESCRIPTOR_RETRY_MS = 1000;
export const CONTROLS_BUSY = "Controls busy: camera in use";

export interface CameraSessionData {
  descriptor: CameraDescriptor;
  /** When the controls were last read from the camera (descriptor or re-read), ms. */
  controlsReadAt: number;
}

export type DescriptorPhase =
  /** Status is not fresh: the camera's state is unknown. */
  | "unknown"
  /** Fresh status shows no camera. */
  | "no-camera"
  /** Connected; the first read is in flight or retrying. */
  | "loading"
  /** The camera answered `409 camera_busy`; retrying. */
  | "busy"
  /** Connected; the last read failed for another reason; retrying. */
  | "error"
  | "ready";

export interface CameraSession {
  phase: DescriptorPhase;
  /** Only ever the descriptor of the connection fresh status shows. */
  descriptor: CameraDescriptor | null;
  connectionId: string | null;
  controlsReadAt: number | null;
  /** The last read's failure, verbatim ("Controls busy: camera in use" for a 409). */
  error: string | null;
}

/** The camera block of a fresh status, or null when it shows none. */
function liveCamera(status: EquipmentState | undefined) {
  return status?.camera?.connected === true ? status.camera : null;
}

export function descriptorKey(connectionId: string | null) {
  return ["camera", "descriptor", usesDjangoRelay() ? "relay" : "direct", connectionId ?? "?"] as const;
}

class DescriptorMismatch extends Error {
  constructor() {
    super("The camera descriptor described another connection.");
    this.name = "DescriptorMismatch";
  }
}

function isBusy(error: unknown): boolean {
  const e = error as { status?: unknown; message?: unknown; bodyText?: unknown } | null;
  if (e && e.status === 409) return true;
  const text = `${typeof e?.message === "string" ? e.message : ""} ${typeof e?.bodyText === "string" ? e.bodyText : ""}`;
  return text.includes("camera_busy");
}

function errorText(error: unknown): string {
  if (isBusy(error)) return CONTROLS_BUSY;
  return error instanceof Error && error.message ? error.message : "Camera descriptor unavailable.";
}

/** The connected camera's descriptor, per the rules above. */
export function useCameraDescriptor(): CameraSession {
  const status = useStatusStore((s) => s.data);
  const camera = liveCamera(status);
  const connectionId = camera?.connection_id ?? null;

  const query = useQuery({
    queryKey: descriptorKey(connectionId),
    enabled: camera !== null,
    queryFn: async (): Promise<CameraSessionData> => {
      const descriptor = await achernarApi.getCameraDescriptor();
      const live = liveCamera(useStatusStore.getState().data);
      if (!descriptor.connected || !live) throw new DescriptorMismatch();
      if (live.connection_id && descriptor.connection_id && live.connection_id !== descriptor.connection_id) {
        throw new DescriptorMismatch();
      }
      return { descriptor, controlsReadAt: Date.now() };
    },
    retry: true,
    retryDelay: (failures) => (failures === 0 ? DESCRIPTOR_FIRST_RETRY_MS : DESCRIPTOR_RETRY_MS),
    staleTime: Infinity,
    gcTime: 60_000,
    refetchOnWindowFocus: false,
  });

  if (!status) return { phase: "unknown", descriptor: null, connectionId: null, controlsReadAt: null, error: null };
  if (!camera) return { phase: "no-camera", descriptor: null, connectionId: null, controlsReadAt: null, error: null };

  const data = query.data;
  const usable = data && (!connectionId || !data.descriptor.connection_id || data.descriptor.connection_id === connectionId);
  if (usable) {
    return { phase: "ready", descriptor: data.descriptor, connectionId, controlsReadAt: data.controlsReadAt, error: null };
  }
  const failure = query.failureReason ?? query.error;
  const busy = failure ? isBusy(failure) : false;
  return {
    phase: busy ? "busy" : failure && !(failure instanceof DescriptorMismatch) ? "error" : "loading",
    descriptor: null,
    connectionId,
    controlsReadAt: null,
    error: failure && !(failure instanceof DescriptorMismatch) ? errorText(failure) : null,
  };
}

/** Patches the cached descriptor for this connection. */
function patchDescriptor(client: QueryClient, connectionId: string | null, patch: (d: CameraDescriptor) => CameraDescriptor, readAt?: number) {
  client.setQueryData<CameraSessionData>(descriptorKey(connectionId), (previous) =>
    previous ? { descriptor: patch(previous.descriptor), controlsReadAt: readAt ?? previous.controlsReadAt } : previous);
}

/** Why a re-read is refused now, or null. */
export function rereadBlockedReason(status: EquipmentState | undefined): string | null {
  const camera = status?.camera;
  if (camera?.status === "exposing" || camera?.exposing === true || status?.busy?.exposing === true) {
    return "Not re-read during an exposure";
  }
  return null;
}

/**
 * Re-reads `camera.parameters` into the cached descriptor. Resolves with the
 * controls, or rejects with the daemon's error (409 camera_busy included).
 */
export async function rereadControls(client: QueryClient, connectionId: string | null): Promise<CamParam[]> {
  const controls = await achernarApi.getCameraParameters();
  patchDescriptor(client, connectionId, (d) => ({ ...d, controls }), Date.now());
  return controls;
}

/** `rereadControls` bound to the app's client and the current connection. */
export function useRereadControls(): () => Promise<CamParam[]> {
  const client = useQueryClient();
  return useCallback(() => {
    const id = liveCamera(useStatusStore.getState().data)?.connection_id ?? null;
    return rereadControls(client, id);
  }, [client]);
}

// ── Format selection ─────────────────────────────────────────────────────

interface FormatSelectionState {
  /** connection_id → chosen format index. */
  byConnection: Readonly<Record<string, number>>;
  select(connectionId: string, index: number): void;
}

export const useFormatSelection = create<FormatSelectionState>((set) => ({
  byConnection: {},
  select: (connectionId, index) => set((s) => ({ byConnection: { ...s.byConnection, [connectionId]: index } })),
}));

/** Today's default (CameraControls.tsx refresh): active while streaming, else first live view, else first. */
export function defaultFormatIndex(descriptor: CameraDescriptor): number {
  if (descriptor.streaming && descriptor.active_format_index !== null) return descriptor.active_format_index;
  const liveview = descriptor.formats.find((f) => f.mode === "liveview");
  return liveview?.index ?? descriptor.formats[0]?.index ?? 0;
}

export interface SelectedFormat {
  index: number | null;
  format: CamFormat | undefined;
  select(index: number): void;
}

/**
 * The format live view starts with. While streaming it is the active format
 * (the select is disabled then: "Stop live view to change format").
 */
export function useSelectedFormat(descriptor: CameraDescriptor | null): SelectedFormat {
  const chosen = useFormatSelection((s) => (descriptor?.connection_id ? s.byConnection[descriptor.connection_id] : undefined));
  const select = useFormatSelection((s) => s.select);
  const index = !descriptor
    ? null
    : descriptor.streaming && descriptor.active_format_index !== null
      ? descriptor.active_format_index
      : chosen ?? defaultFormatIndex(descriptor);
  return {
    index,
    format: descriptor?.formats.find((f) => f.index === index),
    select: (i: number) => {
      if (descriptor?.connection_id) select(descriptor.connection_id, i);
    },
  };
}

// ── Live view ────────────────────────────────────────────────────────────

/**
 * Stage 2 of start verification: a fresh frame since `since`, when a viewer is
 * mounted to see one; undefined (stage 1 alone) when none is.
 */
function freshFrameSince(since: number): () => boolean | undefined {
  return () => {
    const stats = usePreviewStats.getState();
    if (stats.subscribers === 0) return undefined;
    return (stats.lastFreshFrameAt ?? 0) > since;
  };
}

/** Start live view in `formatIndex`. Disabled-state checks are the caller's (canStartLiveView). */
export function startLiveView(client: QueryClient, connectionId: string | null, formatIndex: number, options: { confirmed?: boolean } = {}): RunHandle {
  const handle = runAction("camera.start_stream", {
    payload: { format_index: formatIndex },
    confirmed: options.confirmed,
    freshFrame: freshFrameSince(Date.now()),
  });
  if (handle.ok) {
    void handle.done.then((record) => {
      if (record.state === "verified" || record.state === "verified-late" || record.state === "accepted") {
        patchDescriptor(client, connectionId, (d) => ({ ...d, streaming: true, active_format_index: formatIndex }));
      }
    });
  }
  return handle;
}

export function stopLiveView(client: QueryClient, connectionId: string | null, options: { confirmed?: boolean } = {}): RunHandle {
  const handle = runAction("camera.stop_stream", { confirmed: options.confirmed });
  if (handle.ok) {
    void handle.done.then((record) => {
      if (record.state === "verified" || record.state === "verified-late") {
        patchDescriptor(client, connectionId, (d) => ({ ...d, streaming: false }));
      }
    });
  }
  return handle;
}

// ── Drivers ──────────────────────────────────────────────────────────────

/** `/drivers`, for driver labels and "Not compiled in this build". Rarely changes. */
export function useDriverCapabilities(): DriverCapabilityReport | null {
  const query = useQuery({
    queryKey: ["drivers", usesDjangoRelay() ? "relay" : "direct"],
    queryFn: () => achernarApi.getDriverCapabilities(),
    staleTime: 5 * 60_000,
    retry: 1,
    refetchOnWindowFocus: false,
  });
  return query.data ?? null;
}
