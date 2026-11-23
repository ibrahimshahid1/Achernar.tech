/*
 * StatusChip (redesign plan 4.2, 4.8, 7.2).
 *
 * Glyph, then label, then optional detail and age: "Stale · 6 s",
 * "Exposing · est. 42 of 120 s". The meaning is in the text; the glyph is
 * aria-hidden and the colour is the third channel, never the only one.
 *
 * Variants:
 * - inline: no box, for rows and headers. 20 px (sm) or 24 px (md) high.
 * - outline: a 1 px border-strong box with 2 px corners (tags such as SHADOW).
 * - banner: the tint fill and a 2 px start bar in the status colour. Night
 *   drops the fill for an outline; Critical in Night is the one inverse-video
 *   element (plan 3.4).
 *
 * Labels stay in `fg` (Night status colours are glyph-only, plan 3.3). In
 * Night, Caution and above (Stale included) get a 600-weight label.
 */

import type { ReactNode } from "react";
import { formatAge, MIDDOT } from "@/lib/format";
import { isElevated, type StatusLevel } from "@/lib/status/vocabulary";
import { cn } from "@/lib/utils";
import { StatusGlyph } from "./StatusGlyph";
import { FOCUS_RING, LEVEL_BAR, LEVEL_TINT } from "./tones";

export type StatusChipVariant = "inline" | "outline" | "banner";

export interface StatusChipProps {
  level: StatusLevel;
  label: string;
  detail?: ReactNode;
  /** Epoch ms the state has held since. Rendered as an age "· 6 s" against `now`. */
  since?: number | null;
  /** The clock to measure `since` against. Defaults to Date.now() at render; pass the shared clock. */
  now?: number;
  /** An age in ms, used instead of since/now when the caller already has one. */
  age?: number | null;
  onClick?: () => void;
  variant?: StatusChipVariant;
  /** sm: 20 px, dense rows. md: 24 px, headers. */
  size?: "sm" | "md";
  className?: string;
}

const SIZE: Record<NonNullable<StatusChipProps["size"]>, string> = {
  sm: "min-h-5 gap-1 text-sm",
  md: "min-h-6 gap-1.5 text-base",
};

const VARIANT: Record<StatusChipVariant, string> = {
  inline: "",
  outline: "rounded-sm border border-border-strong px-1.5",
  // Night outlines the other three sides so the status-coloured start bar survives.
  banner:
    "w-full border-l-2 px-2 py-1 night:bg-transparent night:border-y night:border-r night:border-y-border-strong night:border-r-border-strong",
};

function chipAgeMs(props: Pick<StatusChipProps, "age" | "since" | "now">): number | null {
  if (props.age !== undefined && props.age !== null) return props.age;
  if (props.since === undefined || props.since === null) return null;
  return (props.now ?? Date.now()) - props.since;
}

export function StatusChip(props: StatusChipProps) {
  const { level, label, detail, onClick, variant = "inline", size = "sm", className } = props;
  const ageMs = chipAgeMs(props);
  const ageText = ageMs === null ? null : formatAge(ageMs);
  const elevated = isElevated(level);
  const banner = variant === "banner";
  const inverseInNight = banner && level === "critical";

  const classes = cn(
    "inline-flex max-w-full items-center align-middle text-fg",
    SIZE[size],
    VARIANT[variant],
    banner && LEVEL_TINT[level],
    banner && LEVEL_BAR[level],
    inverseInNight && "night:bg-status-critical night:text-fg-inverse night:border-status-critical",
    onClick && cn("cursor-pointer rounded-sm hover:bg-surface-3", FOCUS_RING),
    className,
  );

  const content = (
    <>
      <StatusGlyph level={level} className={cn(inverseInNight && "night:text-fg-inverse")} />
      {/* No truncation: a clipped reason would be lost, and title= is banned. */}
      <span className="min-w-0 text-start">
        <span className={cn(elevated && "night:font-semibold")}>{label}</span>
        {detail !== undefined && detail !== null && detail !== "" ? (
          <span className={cn("text-fg-secondary", inverseInNight && "night:text-fg-inverse")}>
            {` ${MIDDOT} `}
            {detail}
          </span>
        ) : null}
        {ageText !== null ? (
          <span className={cn("text-fg-tertiary", inverseInNight && "night:text-fg-inverse")}>
            {` ${MIDDOT} ${ageText}`}
          </span>
        ) : null}
      </span>
    </>
  );

  const data = { "data-slot": "status-chip", "data-level": level, "data-variant": variant };
  if (onClick) {
    return (
      <button type="button" {...data} onClick={onClick} className={classes}>
        {content}
      </button>
    );
  }
  return (
    <span {...data} className={classes}>
      {content}
    </span>
  );
}
