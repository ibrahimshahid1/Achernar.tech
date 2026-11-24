/*
 * The Camera tab's generated controls (redesign plan 6.1.4).
 *
 * - Writes go through the runner as `camera.set_parameter`, with the control
 *   as the page knew it and a re-read for the verifier, so the chip says
 *   "Applied 800" or "Applied 248 (asked 250)" from the camera's readback.
 * - Re-reads replace today's Refresh button. DSLR users change ISO and
 *   shutter on the body dial, which the daemon does not announce, so the
 *   controls are re-read when the tab is shown, after every camera command
 *   and when the page becomes visible again, never during an exposure (the
 *   daemon would answer 409 camera_busy). A refused write is re-read too, so
 *   the field shows the camera's value rather than the refused one.
 * - After an Indeterminate write, the same control needs the operator's
 *   confirmation before it is sent again (lifecycle rule).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CamParam } from "@/api/achernar";
import { controlLabel, controlValueText } from "@/components/instrument/controlFieldModel";
import { CONTROLS_BUSY, rereadBlockedReason, useRereadControls, type CameraSession } from "@/lib/camera/cameraSession";
import { commandStore, isTerminal, type CommandRecord } from "@/lib/commands/lifecycle";
import { runAction } from "@/lib/commands/runner";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { groupControls, type ControlSection } from "./cameraTabModel";

/** A read this recent counts as "read when the tab was shown". */
export const SHOWN_FRESH_MS = 2000;

export interface PendingResend {
  param: CamParam;
  value: number;
  blockingId: string;
}

export interface CameraControls {
  sections: ControlSection[];
  readAt: number | null;
  /** The last re-read's failure, verbatim ("Controls busy: camera in use" for a 409). */
  rereadError: string | null;
  /** Why a re-read is refused now ("Not re-read during an exposure"), or null. */
  rereadBlocked: string | null;
  reread(): void;
  setControl(param: CamParam, value: number, confirmed?: boolean): void;
  pendingResend: PendingResend | null;
  cancelResend(): void;
}

function isBusy(error: unknown): boolean {
  const e = error as { status?: unknown; message?: unknown; bodyText?: unknown } | null;
  if (e && e.status === 409) return true;
  const text = `${typeof e?.message === "string" ? e.message : ""} ${typeof e?.bodyText === "string" ? e.bodyText : ""}`;
  return text.includes("camera_busy");
}

function rereadErrorText(error: unknown): string {
  if (isBusy(error)) return CONTROLS_BUSY;
  return error instanceof Error && error.message ? error.message : "The controls could not be read.";
}

/**
 * Whether a finished record calls for a re-read here. Capture re-reads in its
 * own flow (capture/captureCommand.ts); an accepted write was re-read by the
 * runner for its verdict; Not sent never reached the camera.
 */
function rereadsAfter(record: CommandRecord): boolean {
  if (!record.action.startsWith("camera.") || record.action === "camera.capture") return false;
  if (record.state === "not-sent") return false;
  if (record.action === "camera.set_parameter" && record.result !== null) return false;
  return true;
}

export function useCameraControls(session: CameraSession): CameraControls {
  const rereadNow = useRereadControls();
  const status = useStatusStore((s) => s.data);
  const [shownAt] = useState(() => Date.now());
  // Set only from the read's own settlement, never synchronously in an effect.
  const [rereadError, setRereadError] = useState<string | null>(null);
  const [pendingResend, setPendingResend] = useState<PendingResend | null>(null);
  const inFlight = useRef(false);
  const ready = session.phase === "ready";
  const readyRef = useRef(ready);
  const mounted = useRef(true);
  // Declared first, so the effects below see this render's phase.
  useEffect(() => {
    readyRef.current = ready;
  });
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const reread = useCallback(() => {
    if (!readyRef.current || inFlight.current) return;
    if (rereadBlockedReason(useStatusStore.getState().data)) return;
    inFlight.current = true;
    rereadNow().then(
      () => {
        if (mounted.current) setRereadError(null);
      },
      (error: unknown) => {
        if (mounted.current) setRereadError(rereadErrorText(error));
      },
    ).finally(() => {
      inFlight.current = false;
    });
  }, [rereadNow]);

  // When the tab is shown: unless the controls were just read (the descriptor itself).
  const readAt = session.controlsReadAt;
  useEffect(() => {
    if (!ready) return;
    if (readAt !== null && readAt >= shownAt - SHOWN_FRESH_MS) return;
    reread();
    // Once per connection, not on every read.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, session.connectionId]);

  // When the page becomes visible again.
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === "visible") reread();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [reread]);

  // After every camera command, whoever sent it.
  useEffect(
    () =>
      commandStore.subscribe((next, previous) => {
        if (next.records === previous.records) return;
        for (let i = next.order.length - 1; i >= 0; i--) {
          const record = next.records[next.order[i]];
          const before = previous.records[next.order[i]];
          if (!record || record === before || !isTerminal(record.state)) continue;
          if (before && isTerminal(before.state)) continue;
          if (rereadsAfter(record)) {
            reread();
            return;
          }
        }
      }),
    [reread],
  );

  const setControl = useCallback(
    (param: CamParam, value: number, confirmed = false) => {
      setPendingResend(null);
      const handle = runAction("camera.set_parameter", {
        payload: { name: param.name, value },
        subject: `${controlLabel(param)} ${controlValueText(param, value)}`,
        control: param,
        readParameters: rereadNow,
        confirmed,
      });
      if (!handle.ok && handle.reason === "confirm-after-indeterminate") {
        setPendingResend({ param, value, blockingId: handle.blockingId });
      }
    },
    [rereadNow],
  );

  const controls = session.descriptor?.controls;
  const sections = useMemo(() => groupControls(controls ?? []), [controls]);

  return {
    sections,
    readAt,
    rereadError,
    rereadBlocked: rereadBlockedReason(status),
    reread,
    setControl,
    pendingResend,
    cancelResend: () => setPendingResend(null),
  };
}
