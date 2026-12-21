import { useId } from "react";
import { MIN_STARS_AT_ENDS, MIN_STARS_AT_MINIMUM } from "@/components/focus/rb2";
import { formatNumber } from "@/lib/format";
import { fitHfrAt, fitLabel, type FocusRunSnapshot } from "./focusRunModel";

const WIDTH = 360;
const HEIGHT = 172;
const LEFT = 42;
const RIGHT = 340;
const TOP = 10;
const BOTTOM = 126;

type Point = { position: number; hfr: number };

function glyph(stars: number) {
  if (stars >= MIN_STARS_AT_MINIMUM) return "filled";
  if (stars >= MIN_STARS_AT_ENDS) return "half";
  return "hollow";
}

function Glyph({ cx, cy, stars }: { cx: number; cy: number; stars: number }) {
  const type = glyph(stars);
  return (
    <g data-focus-tier={type}>
      <circle
        cx={cx}
        cy={cy}
        r={4}
        className={type === "filled" ? "fill-fg stroke-fg" : "fill-surface-1 stroke-fg"}
        strokeWidth={1.5}
      />
      {type === "half" && <path d={`M ${cx} ${cy - 4} a 4 4 0 0 1 0 8 Z`} className="fill-fg" />}
    </g>
  );
}

const sorted = <T extends Point>(points: T[]) => [...points].sort((a, b) => a.position - b.position);

function formatIntervalBounds(lower: number, upper: number): [string, string] {
  for (let decimals = 2; decimals <= 12; decimals += 1) {
    const start = formatNumber(lower, { decimals });
    const end = formatNumber(upper, { decimals });
    if (start !== end) return [start, end];
  }
  return [String(lower), String(upper)];
}

export function VCurveChart({ run, previous }: { run: FocusRunSnapshot; previous?: FocusRunSnapshot }) {
  const intervalDescription = useId();
  const accepted = sorted(run.samples);
  const ghost = previous ? sorted(previous.samples) : [];
  const positions = [...run.sweepPositions, ...accepted.map((sample) => sample.position), ...run.rejected.map((sample) => sample.position)];
  const range = positions.length ? [Math.min(...positions), Math.max(...positions)] : null;
  if (!range) return <p className="text-sm text-fg-secondary">Waiting for sweep positions.</p>;

  const [low, high] = range;
  const rejectionHfr = run.rejected.flatMap((sample) => sample.hfr === null ? [] : [sample.hfr]);
  const fit = run.fit;
  // Draw only over the measured support, never extrapolate across the planned sweep.
  const measuredLow = accepted[0]?.position;
  const measuredHigh = accepted.at(-1)?.position;
  const fitPoints = fit && measuredLow !== undefined && measuredHigh !== undefined && measuredHigh > measuredLow
    ? Array.from({ length: 41 }, (_, index) => {
      const position = measuredLow + (measuredHigh - measuredLow) * index / 40;
      return { position, hfr: fitHfrAt(fit, position) };
    }).filter((point) => Number.isFinite(point.hfr) && point.hfr > 0)
    : [];
  const interval = fit && fitPoints.length > 1 && measuredLow !== undefined && measuredHigh !== undefined &&
    fit.position >= measuredLow && fit.position <= measuredHigh
    ? fit.positionInterval
    : null;
  const intervalBounds = interval && formatIntervalBounds(interval.lower, interval.upper);
  const points = [...accepted, ...ghost, ...fitPoints];
  const hfrs = [...points.map((point) => point.hfr), ...rejectionHfr];
  const hfrMin = hfrs.length ? Math.min(...hfrs) : null;
  const hfrMax = hfrs.length ? Math.max(...hfrs) : null;
  const margin = hfrMin !== null && hfrMax !== null ? Math.max((hfrMax - hfrMin) * 0.09, 0.08) : 0;
  const yMin = Math.max(0, (hfrMin ?? 0) - margin);
  const yMax = (hfrMax ?? 1) + margin;
  const xMin = Math.min(low, ...ghost.map((point) => point.position));
  const xMax = Math.max(high, ...ghost.map((point) => point.position));
  const x = (position: number) => xMax === xMin ? (LEFT + RIGHT) / 2 : LEFT + (position - xMin) / (xMax - xMin) * (RIGHT - LEFT);
  const intervalStart = interval ? x(Math.max(interval.lower, xMin)) : null;
  const intervalEnd = interval ? x(Math.min(interval.upper, xMax)) : null;
  const y = (hfr: number) => BOTTOM - (hfr - yMin) / (yMax - yMin) * (BOTTOM - TOP);
  const path = (samples: Point[]) => samples.map((point) => `${x(point.position)},${y(point.hfr)}`).join(" ");
  const minimum = accepted.reduce<Point | null>(
    (best, sample) => best === null || sample.hfr < best.hfr ? sample : best,
    null,
  );
  const best = run.best_position ?? minimum?.position ?? null;
  const hasBest = best !== null && best >= xMin && best <= xMax;
  const sweepRange = run.sweepPositions.length > 1
    ? [Math.min(...run.sweepPositions), Math.max(...run.sweepPositions)]
    : null;

  return (
    <figure data-slot="focus-v-curve" className="grid min-w-0 gap-1">
      <figcaption className="font-medium">Focus V-curve</figcaption>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`HFR against focuser position, ${accepted.length} measured and ${run.rejected.length} rejected`}
        aria-describedby={interval ? intervalDescription : undefined}
        className="w-full overflow-visible font-mono text-xs"
      >
        {sweepRange && (
          <rect
            x={x(sweepRange[0])}
            y={TOP}
            width={x(sweepRange[1]) - x(sweepRange[0])}
            height={BOTTOM - TOP}
            className="fill-surface-3"
            data-focus-mark="sweep-range"
          />
        )}
        <path d={`M ${LEFT} ${TOP} V ${BOTTOM} H ${RIGHT}`} fill="none" className="stroke-viz-grid" />
        {hfrMin !== null && hfrMax !== null && (
          <g className="fill-fg-secondary">
            <text x={LEFT - 5} y={TOP + 8} textAnchor="end">{formatNumber(yMax, { decimals: 2 })}</text>
            <text x={LEFT - 5} y={BOTTOM} textAnchor="end">{formatNumber(yMin, { decimals: 2 })}</text>
          </g>
        )}
        <g className="fill-fg-secondary">
          <text x={LEFT} y={145}>{formatNumber(xMin)}</text>
          {xMax !== xMin && <text x={RIGHT} y={145} textAnchor="end">{formatNumber(xMax)}</text>}
          <text x={(LEFT + RIGHT) / 2} y={166} textAnchor="middle">Focuser position (steps)</text>
          <text transform={`translate(10 ${(TOP + BOTTOM) / 2}) rotate(-90)`} textAnchor="middle">HFR (px)</text>
        </g>
        {ghost.length > 0 && (
          <polyline
            points={path(ghost)}
            fill="none"
            strokeDasharray="1 4"
            strokeLinecap="round"
            strokeWidth={2}
            className="stroke-fg-secondary"
            data-focus-mark="prior"
          />
        )}
        {fitPoints.length > 1 && (
          <polyline points={path(fitPoints)} fill="none" strokeWidth={2} className="stroke-viz-cursor" data-focus-mark="fit" />
        )}
        {hasBest && (
          <line
            x1={x(best)}
            x2={x(best)}
            y1={TOP}
            y2={BOTTOM}
            strokeDasharray="4 3"
            className="stroke-fg"
            data-focus-mark="best"
          />
        )}
        {interval && intervalStart !== null && intervalEnd !== null && (
          <g data-focus-mark="position-interval" className="stroke-viz-cursor" strokeWidth={2} aria-hidden="true">
            <line x1={intervalStart} x2={intervalEnd} y1={BOTTOM - 4} y2={BOTTOM - 4} />
            {interval.lower >= xMin && <line x1={intervalStart} x2={intervalStart} y1={BOTTOM - 8} y2={BOTTOM} />}
            {interval.upper <= xMax && <line x1={intervalEnd} x2={intervalEnd} y1={BOTTOM - 8} y2={BOTTOM} />}
          </g>
        )}
        {accepted.map((sample, index) => (
          <Glyph key={index} cx={x(sample.position)} cy={y(sample.hfr)} stars={sample.starCount} />
        ))}
        {run.rejected.map((sample, index) => (
          <path
            key={index}
            d="M -4 -4 L 4 4 M 4 -4 L -4 4"
            transform={`translate(${x(sample.position)} ${sample.hfr === null ? BOTTOM + 7 : y(sample.hfr)})`}
            strokeWidth={1.5}
            className="stroke-fg"
            data-focus-mark="rejected"
          />
        ))}
      </svg>
      <p className="text-xs text-fg-secondary">● ≥15 stars · ◐ 8–14 · ○ &lt;8 · × rejected</p>
      {accepted.length === 0 && <p className="text-sm text-fg-secondary">Waiting for measured HFR.</p>}
      {hasBest && run.best_position !== null && (
        <p className="text-sm text-fg-secondary">Best position · {formatNumber(best)} steps</p>
      )}
      {minimum && run.best_position === null && (
        <p className="text-sm text-fg-secondary">
          Lowest measured HFR · {formatNumber(minimum.hfr, { decimals: 2 })} px at {formatNumber(minimum.position)} steps
        </p>
      )}
      {fit && fitPoints.length > 1 && (
        <p className="text-sm text-fg-secondary">
          {fitLabel(fit)} fit · predicted HFR {formatNumber(fit.hfr, { decimals: 2 })} px
          {run.hfrSource === "fqe_prototype" && " · prototype FQE where available"}
        </p>
      )}
      {interval && intervalBounds && (
        <p id={intervalDescription} data-slot="focus-position-interval" className="text-sm text-fg-secondary">
          Fitted position · approximate {interval.level * 100}% confidence interval · {intervalBounds[0]} to {intervalBounds[1]} steps
        </p>
      )}
      {previous && <p className="text-xs text-fg-secondary">Dotted · previous converged sweep</p>}
      {run.rejected.some((sample) => sample.hfr === null) && (
        <p className="text-xs text-fg-secondary">Crosses below the axis mark rejected frames without HFR.</p>
      )}
      {(accepted.length > 0 || run.rejected.length > 0) && (
        <details className="text-sm">
          <summary className="cursor-pointer">Sweep measurements</summary>
          <ul className="grid gap-1 pt-1 font-mono text-xs">
            {run.samples.map((sample, index) => (
              <li key={index}>
                {formatNumber(sample.position)} steps · {formatNumber(sample.hfr, { decimals: 2 })} px HFR · {sample.starCount} stars
                {sample.fitHfr !== null && ` · fit used ${formatNumber(sample.fitHfr, { decimals: 2 })} px`}
              </li>
            ))}
            {run.rejected.map((sample, index) => (
              <li key={`rejected-${index}`}>
                {formatNumber(sample.position)} steps · Rejected · {sample.reason}
                {sample.hfr !== null && ` · ${formatNumber(sample.hfr, { decimals: 2 })} px HFR`}
                {sample.starCount !== null && ` · ${sample.starCount} stars`}
              </li>
            ))}
          </ul>
        </details>
      )}
    </figure>
  );
}
