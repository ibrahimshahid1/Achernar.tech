/*
 * The camera as Observe sees it: descriptor (keyed by connection), the
 * capability context built with it, and the selected live-view format. The
 * Camera tab reads the same react-query entry and format store, so the
 * viewport's [Start live view] and the tab's share one lifecycle record and
 * one duplicate block (lib/camera/cameraSession).
 */

import { useShallow } from "zustand/react/shallow";
import { useCameraDescriptor, useSelectedFormat } from "@/lib/camera/cameraSession";
import { usePreviewServiceStore } from "@/lib/preview/previewService";
import { usePreviewStats } from "@/lib/preview/stats";
import { useNow, useStatusStore } from "@/lib/telemetry/statusStore";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { selectViewportState, viewportBanners } from "./viewer/viewportState";

export function useObserveCamera() {
  const session = useCameraDescriptor();
  const ctx = useCapabilityContext({ camera: session.descriptor });
  const selected = useSelectedFormat(session.descriptor);
  return { session, ctx, selected };
}

export type ObserveCamera = ReturnType<typeof useObserveCamera>;

/** The 6.1.12 row for the viewport, on the shared 1 s clock and the ≤4 Hz preview stores. */
export function useViewportState(camera: ObserveCamera, frozen: boolean) {
  const now = useNow();
  const status = useStatusStore((s) => s.data);
  const frameShown = usePreviewServiceStore((s) => s.frameShown);
  const stats = usePreviewStats(
    useShallow((s) => ({ waitingSince: s.waitingSince, lastFreshFrameAt: s.lastFreshFrameAt, consistentSkewMs: s.consistentSkewMs })),
  );
  const { ctx } = camera;
  const state = selectViewportState({
    now,
    linkLive: ctx.linkLive,
    camera: ctx.camera,
    startInFlight: ctx.inFlight.some((command) => command.action === "camera.start_stream"),
    frameShown,
    frozen,
    waitingSince: stats.waitingSince,
    lastFreshFrameAt: stats.lastFreshFrameAt,
    consistentSkewMs: stats.consistentSkewMs,
  });
  return { state, banners: viewportBanners(state, status), now, frameShown };
}
