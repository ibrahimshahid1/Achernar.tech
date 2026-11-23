/*
 * Readout, a live value (redesign plan 4.8, 3.6, 3.7, 7.2).
 *
 * A text-micro label, the value in mono with tabular figures, right-aligned
 * with the column's fixed decimals, the unit in fg-secondary, and a meta
 * line in fg-tertiary (method · n · age).
 *
 * States (plan 4.8):
 * - live: the value in fg.
 * - stale: `—` in the value slot, a Stale chip, and "last 2.41 px · 6 s ago"
 *   in meta with the old value dash-underlined. The old value never sits in
 *   the value slot (plan 4.6).
 * - unknown: `—` with aria-label="no data"; an optional reason in meta.
 * - unavailable: `—`, with "Analysis unavailable: <daemon reason>" in meta.
 * - unsupported: the written reason in fg-tertiary, never a dash alone.
 * - estimate: an "est." tag before the value, and a hatched progress bar
 *   when progress is given.
 * A live or estimate Readout without a finite value renders as unknown: a
 * missing number is never drawn as 0.
 */

import { useId, type ReactNode } from "react";
import {
  formatAge,
  formatAgo,
  formatEstimate,
  formatNumber,
  isDisplayable,
  MIDDOT,
  NBSP,
  unitTakesSpace,
  withUnit,
  type Formatter,
} from "@/lib/format";
import { cn } from "@/lib/utils";
import { NoData } from "./NoData";
import { effectiveReadoutState, type ReadoutState } from "./readoutModel";
import { StatusChip } from "./StatusChip";
import { StatusGlyph } from "./StatusGlyph";

export type { ReadoutState } from "./readoutModel";
export type ReadoutSize = "sm" | "md" | "lg" | "xl";

export interface ReadoutProgress {
  value: number;
  max: number;
}

export interface ReadoutProps {
  /** Short label, set in text-micro capitals ("HFR"). */
  label: string;
  value: number | null | undefined;
  unit?: string;
  /** Formats the number only (fixed decimals per column), e.g. `fixed(2)`. */
  format: Formatter;
  state: ReadoutState;
  /** Milliseconds since the value was produced. Live: shown in meta. Stale: "6 s ago". */
  age?: number | null;
  /** Stale only: the last good value, shown in meta, never in the value slot. */
  lastKnown?: number | null;
  /** How the value was obtained ("classical"). */
  method?: string;
  /** Sample count: a number renders "n = 38"; a string is shown as given ("38 stars"). */
  n?: number | string;
  /** Unknown / unavailable / unsupported: why there is no value. */
  reason?: string;
  /** Estimate only: progress for the hatched bar. */
  progress?: ReadoutProgress | null;
  size?: ReadoutSize;
  className?: string;
}

const VALUE_SIZE: Record<ReadoutSize, string> = {
  sm: "text-sm",
  md: "text-md",
  lg: "text-readout",
  xl: "text-readout-lg",
};

const UNIT_SIZE: Record<ReadoutSize, string> = {
  sm: "text-sm",
  md: "text-sm",
  lg: "text-base",
  xl: "text-lg",
};

const DEFAULT_UNSUPPORTED = "Not supported";
const NO_REASON = "no reason reported";

function Unit({ unit, size }: { unit: string; size: ReadoutSize }) {
  const spaced = unitTakesSpace(unit);
  return (
    <>
      {/* Copy and screen readers get "2.84 px"; the visible gap is the .u margin (plan 3.7). */}
      {spaced ? <span className="sr-only">{NBSP}</span> : null}
      <span className={cn("u font-sans text-fg-secondary", UNIT_SIZE[size], spaced && "ml-[0.25em]")}>{unit}</span>
    </>
  );
}

function HatchedProgress({ progress, label, valueText }: { progress: ReadoutProgress; label: string; valueText: string }) {
  const patternId = `hatch-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const max = progress.max > 0 ? progress.max : 1;
  const fraction = Math.min(1, Math.max(0, progress.value / max));
  return (
    <div
      role="progressbar"
      aria-label={`${label}, estimated progress`}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={Math.min(max, Math.max(0, progress.value))}
      aria-valuetext={valueText}
      data-slot="readout-progress"
      className="mt-1 h-1.5 w-full bg-surface-3 text-status-active"
    >
      <svg width="100%" height="100%" aria-hidden="true" focusable="false" className="block">
        <defs>
          <pattern id={patternId} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="2" height="4" fill="currentColor" />
          </pattern>
        </defs>
        <rect width={`${fraction * 100}%`} height="100%" fill={`url(#${patternId})`} />
      </svg>
    </div>
  );
}

function joinMeta(parts: ReactNode[]): ReactNode {
  const present = parts.filter((p) => p !== null && p !== undefined && p !== "");
  if (present.length === 0) return null;
  return present.map((part, i) => (
    <span key={i}>
      {i > 0 ? ` ${MIDDOT} ` : null}
      {part}
    </span>
  ));
}

export function Readout(props: ReadoutProps) {
  const { label, value, unit, format, age, lastKnown, method, n, reason, progress, size = "md", className } = props;
  const labelId = `${useId()}-label`;
  const state = effectiveReadoutState(props.state, value);
  const count = n === undefined ? null : typeof n === "number" ? `n = ${formatNumber(n)}` : n;

  let valueSlot: ReactNode;
  let meta: ReactNode = null;
  let bar: ReactNode = null;

  switch (state) {
    case "live":
    case "estimate": {
      const digits = format(value as number, { mono: true });
      valueSlot = (
        <>
          {state === "estimate" ? (
            <span
              data-slot="estimate-tag"
              className="mr-1.5 self-center rounded-sm border border-border-strong px-1 font-sans text-xs text-fg-secondary"
            >
              est.
            </span>
          ) : null}
          <span className="text-fg">{digits}</span>
          {unit ? <Unit unit={unit} size={size} /> : null}
        </>
      );
      meta = joinMeta([method, count, isDisplayable(age) ? formatAge(age) : null]);
      if (state === "estimate" && progress && isDisplayable(progress.value) && isDisplayable(progress.max)) {
        const text = formatEstimate(`${format(progress.value)} of ${withUnit(format(progress.max), unit)}`);
        bar = <HatchedProgress progress={progress} label={label} valueText={text} />;
      }
      break;
    }
    case "stale": {
      valueSlot = <NoData />;
      const last = isDisplayable(lastKnown) ? (
        <>
          {"last "}
          <span data-slot="last-known" className="underline decoration-dashed underline-offset-2">
            {withUnit(format(lastKnown), unit)}
          </span>
        </>
      ) : (
        "no earlier value"
      );
      meta = joinMeta([last, isDisplayable(age) ? formatAgo(age) : "age unknown"]);
      break;
    }
    case "unknown":
      valueSlot = <NoData />;
      meta = joinMeta([reason]);
      break;
    case "unavailable":
      valueSlot = <NoData />;
      meta = joinMeta([`Analysis unavailable: ${reason || NO_REASON}`]);
      break;
    case "unsupported":
      valueSlot = (
        <span className="inline-flex items-center gap-1 font-sans text-sm text-fg-tertiary">
          <StatusGlyph level="unsupported" />
          {reason || DEFAULT_UNSUPPORTED}
        </span>
      );
      break;
  }

  return (
    <div
      role="group"
      aria-labelledby={labelId}
      data-slot="readout"
      data-state={state}
      className={cn("flex min-w-0 flex-col", className)}
    >
      <div className="flex min-h-5 items-center justify-between gap-2">
        <span id={labelId} className="text-micro uppercase text-fg-secondary">
          {label}
        </span>
        {state === "stale" ? <StatusChip level="stale" label="Stale" /> : null}
      </div>
      <div
        data-slot="readout-value"
        className={cn(
          "flex flex-wrap items-baseline justify-end text-right font-mono tabular-nums [font-variant-ligatures:none]",
          VALUE_SIZE[size],
        )}
      >
        {valueSlot}
      </div>
      {bar}
      {meta !== null ? (
        <div data-slot="readout-meta" className="text-right text-xs text-fg-tertiary">
          {meta}
        </div>
      ) : null}
    </div>
  );
}
