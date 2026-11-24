/*
 * One banner row at the top of the workspace column (plan 4.8 "Banner"):
 * the tint fill, a 2 px start bar in the status colour, the glyph, the
 * title and evidence, then the actions. StatusChip's banner variant carries
 * the tint, the bar and Night's rules (outlined; Critical is the one
 * inverse-video element); the action strip repeats the same surface.
 *
 * Banners render outside every error boundary (D22) and never take focus.
 */

import type { ReactNode } from "react";
import { StatusChip } from "@/components/instrument";
import { LEVEL_TINT } from "@/components/instrument/tones";
import type { StatusLevel } from "@/lib/status/vocabulary";
import { cn } from "@/lib/utils";

export interface BannerRowProps {
  level: StatusLevel;
  title: string;
  detail?: ReactNode;
  since?: number | null;
  now?: number;
  actions?: ReactNode;
  kind: string;
}

export function BannerRow({ level, title, detail, since, now, actions, kind }: BannerRowProps) {
  const critical = level === "critical";
  return (
    <div data-slot="shell-banner" data-banner={kind} data-level={level} className="flex min-w-0 items-stretch border-b border-border">
      <StatusChip
        variant="banner"
        level={level}
        label={title}
        detail={detail}
        since={since}
        now={now}
        size="md"
        className={cn("min-w-0 flex-1 rounded-none px-3 py-1.5", critical && "night:text-lg")}
      />
      {actions ? (
        <div
          className={cn(
            "flex shrink-0 flex-wrap items-center justify-end gap-1 px-2 py-1",
            LEVEL_TINT[level],
            "night:border-y night:border-r night:border-border-strong night:bg-transparent",
            critical && "night:border-status-critical night:bg-status-critical",
          )}
        >
          {actions}
        </div>
      ) : null}
    </div>
  );
}
