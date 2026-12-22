import { useId, useRef } from "react";
import { useResolvedTheme } from "@/lib/theme/prefs";
import { useAmbientTheme, wellThemeFor } from "@/lib/theme/useThemeTokens";
import { cn } from "@/lib/utils";
import { SKY_BANDS, TONIGHT_DAY, type AltitudeSample, type SkyBand, type SkySegment } from "./tonightModel";

const PLOT_WIDTH = 600;
const PLOT_HEIGHT = 220;
const TIMES = [0, 0.25, 0.5, 0.75, 1];
const ALTITUDES = [90, 45, 0, -45, -90];
const BAND_FILL: Record<SkyBand, string> = {
  Daylight: "fill-viz-axis/50",
  "Civil twilight": "fill-viz-axis/35",
  "Nautical twilight": "fill-viz-axis/25",
  "Astronomical twilight": "fill-viz-axis/15",
  Night: "fill-plot",
};

const TIME_FORMAT = {
  local: new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", hourCycle: "h23" }),
  utc: new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "UTC" }),
};

function TimeAxis({ start, zone }: { start: number; zone: "local" | "utc" }) {
  return (
    <div className="min-w-0">
      <div className="flex justify-between text-xs font-medium text-fg">
        <span>{zone === "local" ? "Local" : "UTC"}</span>
        {zone === "local" && <span className="text-fg-secondary">Device time</span>}
      </div>
      <div className="relative h-5 font-mono text-xs text-fg-secondary" data-time-axis={zone}>
        {TIMES.map((fraction) => {
          const date = new Date(start + fraction * TONIGHT_DAY);
          return (
            <time
              key={fraction}
              dateTime={date.toISOString()}
              style={{ left: `${fraction * 100}%` }}
              className={cn("absolute tabular-nums", fraction === 1 ? "-translate-x-full" : fraction !== 0 && "-translate-x-1/2")}
            >
              {TIME_FORMAT[zone].format(date)}
            </time>
          );
        })}
      </div>
    </div>
  );
}

function altitudeY(altitude: number) {
  return (90 - altitude) / 180 * PLOT_HEIGHT;
}

interface TonightChartProps {
  start: number;
  now: number;
  bands: SkySegment[];
  moon: AltitudeSample[];
  target: AltitudeSample[] | undefined;
  targetName?: string;
}

export function TonightChart({ start, now, bands, moon, target, targetName }: TonightChartProps) {
  const legendId = useId();
  const well = useRef<HTMLElement>(null);
  const ambient = useAmbientTheme(well);
  const defaultTheme = useResolvedTheme();
  const x = (time: number) => (time - start) / TONIGHT_DAY * PLOT_WIDTH;
  const polyline = (samples: AltitudeSample[]) =>
    samples.map(({ time, altitude }) => `${x(time).toFixed(2)},${altitudeY(altitude).toFixed(2)}`).join(" ");
  return (
    <figure
      ref={well}
      data-slot="tonight-chart"
      data-theme={wellThemeFor(ambient ?? defaultTheme)}
      className="grid min-w-0 gap-2 border border-border bg-plot p-2"
    >
      <div className="grid min-w-0 grid-cols-[2.75rem_minmax(0,1fr)] gap-x-2">
        <div className="col-start-2"><TimeAxis start={start} zone="local" /></div>
        <div aria-hidden="true" className="relative row-start-2 font-mono text-xs text-fg-secondary">
          {ALTITUDES.map((altitude) => (
            <span
              key={altitude}
              style={{ top: `${altitudeY(altitude) / PLOT_HEIGHT * 100}%` }}
              className="absolute end-0 -translate-y-1/2 tabular-nums"
            >
              {altitude < 0 ? `−${Math.abs(altitude)}` : altitude}°
            </span>
          ))}
        </div>
        <div className="col-start-2 row-start-2 overflow-hidden border border-border">
          <svg
            role="img"
            aria-label={`Tonight altitude chart, Moon${targetName ? ` and ${targetName}` : ""}`}
            aria-describedby={legendId}
            viewBox={`0 0 ${PLOT_WIDTH} ${PLOT_HEIGHT}`}
            preserveAspectRatio="none"
            className="block h-48 w-full sm:h-60"
          >
            <rect width={PLOT_WIDTH} height={PLOT_HEIGHT} className="fill-plot" />
            {bands.map(({ begin, end, band }) => (
              <rect
                key={begin}
                x={x(begin)}
                y={0}
                width={x(end) - x(begin)}
                height={PLOT_HEIGHT}
                className={BAND_FILL[band]}
                data-sky-band={band}
              />
            ))}
            {TIMES.slice(1, -1).map((fraction) => (
              <line
                key={fraction}
                x1={fraction * PLOT_WIDTH} x2={fraction * PLOT_WIDTH}
                y1={0} y2={PLOT_HEIGHT}
                className="stroke-viz-axis/35"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {ALTITUDES.slice(1, -1).map((altitude) => (
              <line
                key={altitude}
                x1={0} x2={PLOT_WIDTH}
                y1={altitudeY(altitude)} y2={altitudeY(altitude)}
                className={altitude === 0 ? "stroke-fg-secondary" : "stroke-viz-axis/35"}
                vectorEffect="non-scaling-stroke"
              />
            ))}
            <polyline
              data-curve="moon"
              points={polyline(moon)}
              fill="none"
              className="stroke-fg"
              strokeWidth={2}
              strokeDasharray="6 4"
              vectorEffect="non-scaling-stroke"
            />
            {target && (
              <polyline
                data-curve="target"
                points={polyline(target)}
                fill="none"
                className="stroke-chart-1"
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
              />
            )}
            {now >= start && now < start + TONIGHT_DAY && (
              <line
                data-now=""
                x1={x(now)} x2={x(now)}
                y1={0} y2={PLOT_HEIGHT}
                className="stroke-fg"
                strokeDasharray="1 4"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
            )}
          </svg>
        </div>
        <div className="col-start-2 row-start-3 pt-1.5"><TimeAxis start={start} zone="utc" /></div>
      </div>
      <figcaption id={legendId} className="grid gap-2 text-xs text-fg-secondary">
        <ul className="flex flex-wrap gap-x-4 gap-y-1">
          <li className="flex items-center gap-1.5"><span aria-hidden="true" className="w-5 border-t-2 border-dashed border-fg" />Moon</li>
          {targetName && (
            <li className="flex items-center gap-1.5">
              <span aria-hidden="true" className="w-5 border-t-2 border-chart-1" />{targetName}
            </li>
          )}
          <li className="flex items-center gap-1.5"><span aria-hidden="true" className="w-5 border-t-2 border-dotted border-fg" />Now</li>
        </ul>
        <ul className="flex flex-wrap gap-x-3 gap-y-1">
          {SKY_BANDS.map((band) => (
            <li key={band} className="flex items-center gap-1.5">
              <svg viewBox="0 0 12 12" className="size-3 border border-border bg-plot" aria-hidden="true">
                <rect width={12} height={12} className={BAND_FILL[band]} />
              </svg>
              {band}
            </li>
          ))}
        </ul>
      </figcaption>
    </figure>
  );
}
