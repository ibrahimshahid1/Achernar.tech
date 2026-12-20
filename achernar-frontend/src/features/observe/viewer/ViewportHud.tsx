/*
 * The HUD plates on the image (plan 6.1.2 "HUD"): provenance top left
 * (always present while a frame shows), frame age top right, the cursor
 * readout bottom left ("x, y · RGB r g b (display)", 8-bit display values,
 * never ADU), zoom bottom right. Bands for Freeze, no daemon link and a
 * capture in progress sit at the top. Everything reads stores published at
 * 4 Hz or less; the frame age ticks at 4 Hz while a frame is shown.
 */

import { useEffect, useState, type ReactNode } from "react";
import { useShallow } from "zustand/react/shallow";
import { StatusChip } from "@/components/instrument";
import { formatAge, formatClock } from "@/lib/format";
import { usePreviewServiceStore } from "@/lib/preview/previewService";
import { usePreviewStats } from "@/lib/preview/stats";
import { formatZoom } from "@/lib/preview/view";
import { UI_PUBLISH_INTERVAL_MS } from "@/lib/preview/throttle";
import { cn } from "@/lib/utils";
import { useObserveStore } from "../observeStore";
import { formatCursor, useViewerHud } from "./hudStore";
import { provenanceText } from "./provenance";
import type { ViewportBanner } from "./viewportState";

const PLATE = "pointer-events-none bg-well-plate px-1.5 py-0.5 font-mono text-xs text-well-fg";

function useTicker(active: boolean, intervalMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(id);
  }, [active, intervalMs]);
  return now;
}

export interface ViewportHudProps {
  showFrame: boolean;
  banners: readonly ViewportBanner[];
  liveStretch: boolean | null;
  simulated: boolean;
  mono16: boolean;
  /** Focus mode: its chip and provenance replace the live provenance line's place. */
  extra?: ReactNode;
  /** The shared 1 s clock, for the freeze timer. */
  now: number;
}

export function ViewportHud({ showFrame, banners, liveStretch, simulated, mono16, extra, now }: ViewportHudProps) {
  const hud = useViewerHud(
    useShallow((s) => ({
      zoom: s.zoom,
      fit: s.fit,
      cursor: s.cursor,
      renderer: s.renderer,
      boost: s.boost,
      frameTimestampMs: s.frameTimestampMs,
    })),
  );
  const transport = usePreviewServiceStore((s) => s.transport);
  const stats = usePreviewStats(
    useShallow((s) => ({ fps: s.fps, displayedFps: s.displayedFps, width: s.width, height: s.height, encoding: s.encoding })),
  );
  const stretch = useObserveStore((s) => s.stretch);
  const frozenAt = useObserveStore((s) => s.frozenAt);
  const tick = useTicker(showFrame && frozenAt === null, UI_PUBLISH_INTERVAL_MS);

  const provenance = provenanceText({
    transport,
    encoding: stats.encoding,
    mono16,
    width: stats.width,
    height: stats.height,
    fps: stats.fps,
    displayedFps: stats.displayedFps,
    stretch,
    renderer: hud.renderer,
    liveStretch,
    simulated,
  });
  const ageMs = hud.frameTimestampMs === null ? null : Math.max(0, (frozenAt === null ? tick : now) - hud.frameTimestampMs);
  const zoomText = hud.zoom === null ? "—" : `${hud.fit ? "Fit · " : ""}${formatZoom(hud.zoom)}`;

  return (
    <div data-slot="viewport-hud" className="pointer-events-none absolute inset-0 flex flex-col justify-between gap-1 p-1.5">
      <div className="flex flex-col gap-1">
        {frozenAt !== null ? (
          <p data-slot="freeze-band" className={cn(PLATE, "self-center font-sans text-sm font-semibold")}>
            {`DISPLAY FROZEN · acquisition continues · ${formatClock(Math.max(0, now - frozenAt))}`}
          </p>
        ) : null}
        {banners.map((banner) => (
          <div key={banner.key} className="pointer-events-none self-center bg-well-plate px-1.5">
            <StatusChip level={banner.level} label={banner.label} detail={banner.detail} />
          </div>
        ))}
        {showFrame ? (
          <div className="flex items-start justify-between gap-2">
            <div className="flex min-w-0 flex-col items-start gap-1">
              <p data-slot="provenance" className={cn(PLATE, "max-w-full break-words")}>
                {provenance}
              </p>
              {hud.renderer !== "canvas2d" && stretch === "boost" && hud.boost === "no-range" ? (
                <p className={cn(PLATE, "font-sans")}>No signal range to stretch</p>
              ) : null}
              {extra}
            </div>
            <p data-slot="frame-age" className={cn(PLATE, "shrink-0")}>{`frame ${formatAge(ageMs)}`}</p>
          </div>
        ) : null}
      </div>
      {showFrame ? (
        <div className="flex items-end justify-between gap-2">
          <p data-slot="cursor-readout" className={PLATE}>{formatCursor(hud.cursor)}</p>
          <p data-slot="zoom-readout" className={cn(PLATE, "shrink-0")}>{zoomText}</p>
        </div>
      ) : null}
    </div>
  );
}
