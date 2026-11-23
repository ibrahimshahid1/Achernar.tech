/*
 * PlannedNotice (redesign plan 1.2 "Never fake", 4.8, 7.2).
 *
 * "Planned — {feature}. Requires {dependency}." with the circle-dashed glyph
 * in fg-tertiary. It names what the feature waits on and offers nothing to
 * click: no sample numbers, no skeletons.
 */

import { cn } from "@/lib/utils";
import { StatusGlyph } from "./StatusGlyph";

export interface PlannedNoticeProps {
  feature: string;
  requires: string;
  className?: string;
}

const stripPeriod = (text: string) => text.trim().replace(/\.+$/, "");

export function PlannedNotice({ feature, requires, className }: PlannedNoticeProps) {
  return (
    <p data-slot="planned-notice" className={cn("flex items-start gap-1.5 text-sm text-fg-tertiary", className)}>
      <StatusGlyph level="not-configured" className="mt-0.5" />
      <span>
        {`Planned — ${stripPeriod(feature)}. Requires ${stripPeriod(requires)}.`}
      </span>
    </p>
  );
}
