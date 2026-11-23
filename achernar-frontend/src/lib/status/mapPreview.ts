/*
 * Browser-side preview state (redesign plan 4.3, `MjpegLiveView` row; 4.6).
 *
 * This is the freshness of frames in this browser, a separate chip from the
 * daemon's "Live view on" flag (plan 4.1).
 */

import { formatAge, formatQuantity, isDisplayable } from "@/lib/format";
import { withReason, type StatusView } from "./statusView";

/** `MjpegLiveView`'s `StreamState`. */
export type PreviewStreamState = "idle" | "connecting" | "waiting" | "live" | "error";

/** Frames older than this are not fresh (`shouldShowPreview` in `cameraPreview.ts`). */
export const PREVIEW_FRAME_STALE_MS = 3000;

export interface PreviewInput {
  state: PreviewStreamState;
  now: number;
  /** Epoch ms of the newest fresh frame; when none has arrived, when waiting began. */
  lastFrameAt?: number | null;
  /** Fresh frames per second, as `PreviewFrameTracker.fps` reports it. */
  fps?: number | null;
  /** The viewer's message for `error` (the failed start's reason). */
  message?: string | null;
}

export function mapPreview(input: PreviewInput): StatusView {
  switch (input.state) {
    case "idle":
      return { level: "off", label: "Preview off" };
    case "connecting":
      return { level: "active", label: "Connecting preview" };
    case "waiting": {
      const gap = isDisplayable(input.lastFrameAt) ? input.now - input.lastFrameAt : null;
      if (gap !== null && gap > PREVIEW_FRAME_STALE_MS) {
        return { level: "caution", label: `No fresh frame for ${formatAge(gap)}` };
      }
      return { level: "active", label: "Waiting for frames" };
    }
    case "live": {
      // The first frames arrive before the tracker has a rate.
      const detail = isDisplayable(input.fps) && input.fps > 0 ? formatQuantity(input.fps, "fps", { decimals: 1 }) : null;
      return { level: "normal", label: "Receiving", ...(detail === null ? {} : { detail }) };
    }
    case "error":
      return { level: "serious", label: withReason("Preview failed", input.message) };
  }
}
