/*
 * CommandStatusChip (redesign plan 4.5, 4.8, 7.2).
 *
 * One lifecycle record, in the plan's words (`describe()` in
 * lib/commands/lifecycle.ts): "Requested ISO 800…", "Exposing · est. 42 of
 * 120 s", "Applied 30 s (asked 45 s)", "Rejected: camera_busy",
 * "Verified · late".
 *
 * While the record is in flight a static "Working… 00:12" timer follows the
 * chip (plan 1.3: no spinners). A finished record shows its terminal wording,
 * then the plain-language line and the daemon's or relay's own text verbatim
 * on their own lines (rule 6), never only one of them.
 */

import { useEffect } from "react";
import { describe, isTerminal, type CommandRecord } from "@/lib/commands/lifecycle";
import { formatClock } from "@/lib/format";
import { acquireClock, useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { StatusChip } from "./StatusChip";

export interface CommandStatusChipProps {
  record: CommandRecord;
  /** The registry label ("Start live view"), for "Requested start live view…" when the record names no subject. */
  actionLabel?: string;
  /** A fixed clock (Lab, tests). Without it the shared 1 s clock runs while the record is in flight. */
  now?: number;
  size?: "sm" | "md";
  className?: string;
}

export function CommandStatusChip({ record, actionLabel, now, size = "sm", className }: CommandStatusChipProps) {
  const working = !isTerminal(record.state);
  const ticking = working && now === undefined;
  useEffect(() => (ticking ? acquireClock() : undefined), [ticking]);
  const clock = useStatusStore((state) => (ticking ? state.now : 0));
  const at = now ?? (ticking ? clock : undefined);

  const shown = describe(record, { actionLabel, now: at });
  const started = record.requestedAt ?? record.createdAt;

  return (
    <div data-slot="command-status" data-state={record.state} className={cn("flex min-w-0 flex-col gap-0.5", className)}>
      <div className="flex min-w-0 flex-wrap items-center gap-x-2">
        <StatusChip level={shown.level} label={shown.label} size={size} />
        {working && at !== undefined ? (
          <span data-slot="working" className="font-mono text-xs tabular-nums text-fg-tertiary">
            {`Working… ${formatClock(at - started)}`}
          </span>
        ) : null}
      </div>
      {shown.plain ? (
        <p data-slot="command-plain" className="text-sm text-fg-secondary">
          {shown.plain}
        </p>
      ) : null}
      {shown.detail ? (
        <p data-slot="command-detail" className="break-words font-mono text-xs text-fg-tertiary">
          {shown.detail}
        </p>
      ) : null}
    </div>
  );
}
