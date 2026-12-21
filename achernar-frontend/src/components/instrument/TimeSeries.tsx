/*
 * TimeSeries, a uPlot wrapper in a plot well (redesign plan D7, 3.5, 3.13, 7.2).
 *
 * The well carries data-theme (Graphite in Daylight, so wells stay dark) and
 * data-night="authored"; so does uPlot's canvas, which draws from Night
 * tokens and must not get the luma filter (plan 3.4). Strokes read the
 * current tokens through useThemeTokens, so a theme change is redraw(false);
 * entering or leaving Night recreates the chart for its dash patterns.
 * setData is throttled to 4 Hz or less and paused while the page or the well
 * is hidden. Decisions live in timeSeriesModel.ts; this file only wires them.
 */

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import uPlot from "uplot";
import { useAmbientTheme, useThemeTokens, wellThemeFor, type ThemeTokens } from "@/lib/theme/useThemeTokens";
import { cn } from "@/lib/utils";
import {
  buildChartOptions,
  DASH_PATTERN,
  createRedrawScheduler,
  isEmptyData,
  seriesDash,
  seriesStructureKey,
  toGapAware,
  visibleSeries,
  type SeriesSpec,
  type TickZone,
  type TimeSeriesSource,
  type VizSlot,
} from "./timeSeriesModel";

export interface TimeSeriesMarkers {
  transitions: readonly number[];
  best?: { atSeconds: number; value: number } | null;
}

export interface TimeSeriesProps {
  source: TimeSeriesSource;
  series: readonly SeriesSpec[];
  /** Accessible description of the chart ("HFR and star count, last 10 min"). */
  label: string;
  /** Trailing window in seconds; omitted shows all data. */
  windowSeconds?: number;
  /** Plot height in px, axes included. */
  height?: number;
  zone?: TickZone;
  className?: string;
  syncKey?: string;
  markers?: TimeSeriesMarkers;
}

/* Legend swatches use the shadcn chart-N colours (= viz-N). Labels stay well-fg-muted. */
const SLOT_TEXT: Record<VizSlot, string> = {
  1: "text-chart-1",
  2: "text-chart-2",
  3: "text-chart-3",
  4: "text-chart-4",
  5: "text-chart-5",
  6: "text-chart-6",
  7: "text-chart-7",
  8: "text-chart-8",
};

/* uPlot's structural CSS, as utilities, so no unlayered stylesheet is imported. */
const UPLOT_LAYOUT = cn(
  "[&_.u-wrap]:relative [&_.u-wrap]:select-none",
  "[&_.u-over]:absolute [&_.u-under]:absolute [&_.u-under]:overflow-hidden",
  "[&_.u-axis]:absolute [&_canvas]:relative [&_canvas]:block",
  "[&_.u-cursor-x]:pointer-events-none [&_.u-cursor-x]:absolute [&_.u-cursor-x]:top-0 [&_.u-cursor-x]:left-0 [&_.u-cursor-x]:h-full",
  "[&_.u-cursor-x]:border-r [&_.u-cursor-x]:border-dashed [&_.u-cursor-x]:border-viz-cursor",
  "[&_.u-cursor-y]:hidden [&_.u-select]:hidden [&_.u-legend]:hidden [&_.u-off]:hidden",
);

export function TimeSeries({ source, series, label, windowSeconds, height = 160, zone = "local", className, syncKey, markers }: TimeSeriesProps) {
  const wellRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<uPlot | null>(null);
  const ambient = useAmbientTheme(wellRef);
  const wellTheme = ambient === null ? undefined : wellThemeFor(ambient);
  const { tokens, theme, version } = useThemeTokens(wellRef);
  const tokensRef = useRef<ThemeTokens | null>(tokens);
  const markersRef = useRef(markers);
  const [empty, setEmpty] = useState(false);

  // Ready once the well has its own theme and the tokens were read under it.
  const ready = tokens !== null && wellTheme !== undefined && theme === wellTheme;
  const night = theme === "night";
  const { shown, hiddenCount } = visibleSeries(series, night);
  const structure = `${seriesStructureKey(shown)}/${windowSeconds ?? ""}/${zone}/${height}/${syncKey ?? ""}`;
  const shownCount = shown.length;

  useLayoutEffect(() => {
    tokensRef.current = tokens;
  }, [tokens]);

  useLayoutEffect(() => {
    markersRef.current = markers;
    if (markers) chartRef.current?.redraw(false);
  }, [markers]);

  // Create; recreate when Night flips or the series structure changes.
  useEffect(() => {
    const el = plotRef.current;
    const initial = tokensRef.current;
    if (!ready || !el || !initial) return;
    const options = buildChartOptions({
      series: shown,
      night,
      getTokens: () => tokensRef.current ?? initial,
      initialTokens: initial,
      width: el.clientWidth || 320,
      height,
      windowSeconds,
      zone,
      syncKey,
      tzDate: (ts) => uPlot.tzDate(new Date(ts * 1000), "Etc/UTC"),
    });
    options.hooks = {
      draw: [(plot) => {
        const visibleMarkers = markersRef.current;
        const colors = tokensRef.current;
        if (!visibleMarkers || !colors) return;
        const { ctx, bbox } = plot;
        ctx.save();
        ctx.beginPath();
        ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
        ctx.clip();
        ctx.strokeStyle = colors.vizCursor;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        for (const at of visibleMarkers.transitions) {
          const x = plot.valToPos(at, "x", true);
          if (x < bbox.left || x > bbox.left + bbox.width) continue;
          ctx.moveTo(x, bbox.top);
          ctx.lineTo(x, bbox.top + bbox.height);
        }
        ctx.stroke();
        if (visibleMarkers.best) {
          const x = plot.valToPos(visibleMarkers.best.atSeconds, "x", true);
          const y = plot.valToPos(visibleMarkers.best.value, "y", true);
          if (Number.isFinite(x) && Number.isFinite(y)) {
            ctx.fillStyle = colors.vizCursor;
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, 2 * Math.PI);
            ctx.fill();
          }
        }
        ctx.restore();
      }],
    };
    const data = toGapAware(source.read(), shown.length);
    const chart = new uPlot(options, data, el);
    // An authored canvas: Night tokens already; the luma filter must skip it.
    chart.ctx.canvas.setAttribute("data-night", "authored");
    chartRef.current = chart;
    setEmpty(isEmptyData(data));
    return () => {
      chart.destroy();
      chartRef.current = null;
    };
    // `shown` is covered by `structure`; `source` changes are handled by the data effect.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, night, structure]);

  // Token change without a Night flip: repaint with the new strokes.
  useEffect(() => {
    chartRef.current?.redraw(false);
  }, [version]);

  // Data: throttled to 4 Hz or less, none while hidden.
  useEffect(() => {
    const well = wellRef.current;
    if (!ready || !well) return;
    const scheduler = createRedrawScheduler(() => {
      const chart = chartRef.current;
      if (!chart) return;
      const data = toGapAware(source.read(), shownCount);
      chart.setData(data);
      setEmpty(isEmptyData(data));
    });
    let intersecting = true;
    const update = () => scheduler.setVisible(!document.hidden && intersecting);
    const io =
      typeof IntersectionObserver === "undefined"
        ? null
        : new IntersectionObserver((entries) => {
            intersecting = entries.some((e) => e.isIntersecting);
            update();
          });
    io?.observe(well);
    document.addEventListener("visibilitychange", update);
    update();
    const unsubscribe = source.subscribe(() => scheduler.request());
    return () => {
      unsubscribe();
      document.removeEventListener("visibilitychange", update);
      io?.disconnect();
      scheduler.dispose();
    };
  }, [ready, source, shownCount]);

  // Size follows the container width.
  useEffect(() => {
    const el = plotRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      const chart = chartRef.current;
      if (chart && el.clientWidth > 0 && el.clientWidth !== chart.width) chart.setSize({ width: el.clientWidth, height });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [height]);

  return (
    <div
      ref={wellRef}
      data-slot="time-series"
      data-theme={wellTheme}
      data-night="authored"
      className={cn("flex min-w-0 flex-col bg-plot text-well-fg", className)}
    >
      <div className="relative">
        <div ref={plotRef} role="img" aria-label={label} className={cn("w-full", UPLOT_LAYOUT)} style={{ height }} />
        {empty ? (
          <p className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-well-fg-muted">
            No data in this window
          </p>
        ) : null}
      </div>
      {shown.length > 0 ? (
        <ul className="flex flex-wrap gap-x-3 gap-y-1 px-2 py-1 text-xs text-well-fg-muted" aria-label="Series">
          {shown.map((s) => {
            const dash = s.dashed ? DASH_PATTERN.dash : seriesDash(s.slot, night);
            return (
              <li key={s.id} className="inline-flex items-center gap-1">
                <svg width="16" height="8" aria-hidden="true" focusable="false" className={SLOT_TEXT[s.slot]}>
                  <line x1="0" y1="4" x2="16" y2="4" stroke="currentColor" strokeWidth="2" strokeDasharray={dash?.join(" ")} />
                </svg>
                {s.unit ? `${s.label} (${s.unit})` : s.label}
              </li>
            );
          })}
        </ul>
      ) : null}
      {hiddenCount > 0 ? (
        <p className="px-2 pb-1 text-xs text-well-fg-muted">
          {`Night shows ${shown.length} of ${series.length} series. Switch to Graphite to see the rest.`}
        </p>
      ) : null}
    </div>
  );
}
