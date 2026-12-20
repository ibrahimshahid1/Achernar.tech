/*
 * Capture through the command runner (redesign plan 4.5, 6.1.5).
 *
 * `captureCameraBundle` (unchanged, rule 8.1-3) decides the route from the
 * daemon's capabilities: a dedicated still on bodies that have one, else a
 * frame from a sensor stream, which it starts first when it is off. This file
 * only adapts it to `runAction("camera.capture", { send })`:
 *
 * - its `capture` goes through `achernarApi.command`, so the runner gets the
 *   relay or direct result itself (202 pending, 502 refusals and all) instead
 *   of `sendFor`'s unwrapped payload or thrown string;
 * - its two refusals before any request ("No camera connected.", "Select an
 *   available sensor stream format before capturing.") become NotSentError,
 *   so they read Not sent, never Indeterminate;
 * - afterwards a committed bundle joins this browser session's captures and
 *   the controls are re-read, because a dedicated still applies its own
 *   shutter and ISO on the body (CameraControls did the same).
 */

import type { QueryClient } from "@tanstack/react-query";
import { achernarApi, type CameraDescriptor, type CamFormat, type CamParam, type CaptureResult } from "@/api/achernar";
import { descriptorKey, rereadBlockedReason, rereadControls, type CameraSessionData } from "@/lib/camera/cameraSession";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import type { CommandRecord } from "@/lib/commands/lifecycle";
import { NotSentError, runAction, type RunHandle } from "@/lib/commands/runner";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { CaptureParams, RelayCommandResult } from "@/types/achernar";
import { isNumericKind } from "@/components/instrument/controlFieldModel";
import { captureCameraBundle } from "./captureCameraBundle";

export interface CaptureTransport {
  command(action: string, payload: Record<string, unknown>): Promise<RelayCommandResult>;
  startCameraStream(formatIndex?: number): Promise<unknown>;
}

const DEFAULT_TRANSPORT: CaptureTransport = {
  command: (action, payload) => achernarApi.command(action, payload),
  startCameraStream: (formatIndex) => achernarApi.startCameraStream(formatIndex),
};

/**
 * The gain a capture sends: the rounded current value of a numeric `gain`
 * control, else none. A DSLR exposes ISO instead, and the daemon reads
 * `gain <= 0` as "leave the body's setting alone", so sending 0 would override
 * the ISO dialled in. New: a selection-kind `gain` (an index, not a gain) is
 * not sent either; CameraControls sent its index.
 */
export function captureGain(controls: readonly CamParam[] | null | undefined): number | undefined {
  const gain = controls?.find((control) => control.name === "gain" && isNumericKind(control.kind));
  return gain && Number.isFinite(gain.current) ? Math.round(gain.current) : undefined;
}

/** What the record carries: the request as the operator set it. */
export function capturePayload(exposure: number, gain: number | undefined): Record<string, unknown> {
  return gain === undefined ? { exposure } : { exposure, gain };
}

/**
 * A `send` for the runner that runs `captureCameraBundle` and hands back the
 * transport's own reply.
 */
export function bundleSend(
  descriptor: CameraDescriptor | null,
  format: CamFormat | undefined,
  params: Pick<CaptureParams, "exposure" | "gain" | "client_request_id">,
  onStreamStarted: () => void,
  transport: CaptureTransport = DEFAULT_TRANSPORT,
): () => Promise<RelayCommandResult> {
  return async () => {
    let requested = false;
    // A holder, so the reply set inside the callback is not narrowed away.
    const sent: { reply: RelayCommandResult | null } = { reply: null };
    try {
      await captureCameraBundle(
        {
          capture: async (body) => {
            requested = true;
            const reply = await transport.command("camera.capture", body as unknown as Record<string, unknown>);
            sent.reply = reply;
            return (reply.payload ?? {}) as unknown as CaptureResult;
          },
          startCameraStream: (formatIndex) => {
            requested = true;
            return transport.startCameraStream(formatIndex);
          },
        },
        descriptor,
        format,
        params,
        onStreamStarted,
      );
    } catch (error) {
      // Nothing left the page: captureCameraBundle's own preconditions.
      if (!requested) throw new NotSentError(error instanceof Error ? error.message : String(error));
      throw error;
    }
    if (sent.reply === null) throw new NotSentError("The capture was not sent.");
    return sent.reply;
  };
}

/** The bundle a finished capture record holds, when the daemon committed one. */
export function committedCapture(record: CommandRecord): CaptureResult | null {
  const result = record.result as Partial<CaptureResult> | null;
  return result && result.status === "committed" && typeof result.id === "string" ? (result as CaptureResult) : null;
}

export interface CaptureRequest {
  client: QueryClient;
  descriptor: CameraDescriptor | null;
  /** The selected format; only a camera without dedicated stills uses it. */
  format: CamFormat | undefined;
  exposure: number;
  gain: number | undefined;
  confirmed?: boolean;
  recoverable?: boolean;
  transport?: CaptureTransport;
}

function liveConnectionId(): string | null {
  return useStatusStore.getState().data?.camera?.connection_id ?? null;
}

/** Capture one bundle through the lifecycle. Availability (`canCapture`) is the caller's. */
export function runCapture(request: CaptureRequest): RunHandle {
  const { client, descriptor, format, exposure, gain } = request;
  const connectionId = descriptor?.connection_id ?? null;
  const onStreamStarted = () => {
    client.setQueryData<CameraSessionData>(descriptorKey(connectionId), (previous) =>
      previous && format
        ? { ...previous, descriptor: { ...previous.descriptor, streaming: true, active_format_index: format.index } }
        : previous);
  };

  const transport = request.transport ?? DEFAULT_TRANSPORT;
  const id = request.recoverable
    ? crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) => n.toString(16).padStart(2, "0")).join("")
    : undefined;
  const correlation = id ? { client_request_id: id } : {};
  const handle = runAction("camera.capture", {
    payload: { ...capturePayload(exposure, gain), ...correlation },
    recovery: id ? {
      windowMs: Math.max(120, exposure + 300) * 1000,
      async lookup() {
        const { ok, payload } = await transport.command("camera.capture_result", correlation);
        if (!ok || payload?.client_request_id !== id) return null;
        if (payload.status === "failed") return {
          error: String(payload.error ?? "Capture failed"),
          code: typeof payload.error_code === "string" ? payload.error_code : null,
        };
        const result = payload.result as Record<string, unknown> | null;
        if (payload.status !== "committed" || result?.status !== "committed" || result.client_request_id !== id ||
            result.id !== payload.frame_id || result.capture_id !== payload.capture_id) return null;
        return { result };
      },
    } : undefined,
    exposureSeconds: exposure,
    confirmed: request.confirmed,
    send: bundleSend(descriptor, format, { exposure, gain, ...correlation }, onStreamStarted, transport),
  });

  if (handle.ok) {
    void handle.done.then((record) => {
      const result = committedCapture(record);
      if (result) useSessionCaptures.getState().record(result, Date.now(), exposure);
      if (record.state === "not-sent" || rereadBlockedReason(useStatusStore.getState().data)) return;
      // A later read failure does not invalidate a saved capture.
      rereadControls(client, liveConnectionId()).catch(() => {});
    });
  }
  return handle;
}
