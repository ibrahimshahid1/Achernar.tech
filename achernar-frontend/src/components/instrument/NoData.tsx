/*
 * The "no data" mark (redesign plan 1.2, 3.7): `—` (U+2014) with
 * aria-label="no data". Unknown is never shown as 0. role="img" makes the
 * label a valid accessible name (aria-label is not allowed on a bare span).
 */

import { NO_DATA, NO_DATA_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

export function NoData({ className }: { className?: string }) {
  return (
    <span role="img" aria-label={NO_DATA_LABEL} data-slot="no-data" className={cn("text-fg-tertiary", className)}>
      {NO_DATA}
    </span>
  );
}
