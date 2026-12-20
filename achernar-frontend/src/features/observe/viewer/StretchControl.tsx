/*
 * StretchControl (plan 6.1.2 "Display transforms", 7.2). Manual parameters and
 * Boost lock are in the Display tab. Unavailable on the
 * Canvas2D renderer, with its reason as visible text.
 */

import { useId } from "react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { BOOST_LABEL, NO_RANGE_LABEL, type StretchMode } from "@/lib/preview/stretch";

export interface StretchControlProps {
  value: StretchMode;
  onChange(value: StretchMode): void;
  available: boolean;
  reason?: string;
  /** Boost's last sample had no signal range. */
  noRange?: boolean;
}

export function StretchControl({ value, onChange, available, reason, noRange }: StretchControlProps) {
  const labelId = useId();
  const note = !available ? reason : value === "boost" ? (noRange ? NO_RANGE_LABEL : BOOST_LABEL) : null;
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5">
      <span id={labelId} className="text-sm text-fg-secondary">
        Stretch
      </span>
      <Select value={value} onValueChange={(next) => onChange(next as StretchMode)} disabled={!available}>
        <SelectTrigger size="sm" aria-labelledby={labelId} aria-keyshortcuts="S" className="h-(--control-h) rounded-sm">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="off">Off</SelectItem>
          <SelectItem value="boost">Boost</SelectItem>
          <SelectItem value="manual">Manual</SelectItem>
        </SelectContent>
      </Select>
      {note ? <span className="whitespace-nowrap text-xs text-fg-tertiary">{note}</span> : null}
    </span>
  );
}
