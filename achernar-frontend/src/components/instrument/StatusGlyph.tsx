/*
 * StatusGlyph (redesign plan 4.2, 3.10, 7.2).
 *
 * Severities are project SVG shapes in a 12 px box, so they stay exact at
 * small sizes and in forced-colors mode: Off a small dot, Standby a ring,
 * Normal a disc, Active a half-filled ring, Caution a square, Serious a
 * diamond, Critical a triangle with its apex up. Qualifiers are Lucide line
 * icons: Unknown circle-help, Stale clock-alert, Unsupported ban, Not
 * configured circle-dashed. Everything draws in `currentColor`.
 *
 * The glyph is always aria-hidden: the text label next to it carries the
 * meaning. A glyph is never rendered without that label (StatusChip does it).
 */

import { Ban, CircleDashed, CircleQuestionMark, ClockExclamationPoint, type LucideIcon } from "lucide-react";
import type { Qualifier, StatusLevel } from "@/lib/status/vocabulary";
import { cn } from "@/lib/utils";
import { LEVEL_TEXT } from "./tones";

export interface StatusGlyphProps {
  level: StatusLevel;
  size?: 12 | 16;
  /** Leave the colour to the parent instead of the level's token. */
  inheritColor?: boolean;
  className?: string;
}

const QUALIFIER_ICON: Readonly<Record<Qualifier, LucideIcon>> = {
  unknown: CircleQuestionMark,
  stale: ClockExclamationPoint,
  unsupported: Ban,
  "not-configured": CircleDashed,
};

/* 1.5 px strokes, 2 px in Night (plan 3.10). non-scaling-stroke keeps them in px at 16. */
const STROKE = "[stroke-width:1.5] night:[stroke-width:2]";

function SeverityShape({ level }: { level: StatusLevel }) {
  switch (level) {
    case "off":
      return <circle cx="6" cy="6" r="2.5" fill="currentColor" />;
    case "standby":
      return <circle cx="6" cy="6" r="4.25" fill="none" stroke="currentColor" vectorEffect="non-scaling-stroke" />;
    case "normal":
      return <circle cx="6" cy="6" r="5" fill="currentColor" />;
    case "active":
      return (
        <>
          <circle cx="6" cy="6" r="4.25" fill="none" stroke="currentColor" vectorEffect="non-scaling-stroke" />
          {/* left half filled */}
          <path d="M6 1.75 A4.25 4.25 0 0 0 6 10.25 Z" fill="currentColor" />
        </>
      );
    case "caution":
      return <rect x="1.5" y="1.5" width="9" height="9" fill="currentColor" />;
    case "serious":
      return <path d="M6 0.5 L11.5 6 L6 11.5 L0.5 6 Z" fill="currentColor" />;
    case "critical":
      return <path d="M6 0.75 L11.5 10.75 L0.5 10.75 Z" fill="currentColor" />;
    default:
      return null;
  }
}

export function StatusGlyph({ level, size = 12, inheritColor = false, className }: StatusGlyphProps) {
  const classes = cn("inline-block shrink-0", STROKE, !inheritColor && LEVEL_TEXT[level], className);
  if (level in QUALIFIER_ICON) {
    const Icon = QUALIFIER_ICON[level as Qualifier];
    return (
      <Icon
        data-slot="status-glyph"
        data-level={level}
        size={size}
        strokeWidth={1.5}
        nonScalingStroke
        aria-hidden="true"
        focusable="false"
        className={classes}
      />
    );
  }
  return (
    <svg
      data-slot="status-glyph"
      data-level={level}
      width={size}
      height={size}
      viewBox="0 0 12 12"
      aria-hidden="true"
      focusable="false"
      className={classes}
    >
      <SeverityShape level={level} />
    </svg>
  );
}
