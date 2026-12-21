/* Shared workspace scroll container and planned Plan and Library entries. */

import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { PlannedNotice, Pane } from "@/components/instrument";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { cn } from "@/lib/utils";

/** A workspace page body: scrolls inside itself; the document never scrolls (plan 6.0). */
export function PageScroll({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div data-slot="page-scroll" className={cn("h-full overflow-y-auto", className)}>
      <div className="mx-auto flex max-w-3xl flex-col gap-px bg-border sm:my-4 sm:border sm:border-border">{children}</div>
    </div>
  );
}

/** Plan 5.1, verbatim. */
export const PLAN_PLANNED = "Plan — planned. Tonight chart: in development. Sequences require a daemon sequence API.";

export function PlanPlanned() {
  return (
    <PageScroll>
      <Pane title="Plan" data-page="planned-workspace" data-workspace="plan">
        <div className="flex max-w-prose flex-col gap-3 p-4">
          <p className="text-base text-fg">{PLAN_PLANNED}</p>
          <PlannedNotice feature="Tonight chart" requires="the offline astronomy-engine chart, in development (milestone M10)" />
          <PlannedNotice feature="Sequences" requires="a daemon sequence API" />
        </div>
      </Pane>
    </PageScroll>
  );
}

export function LibraryPlanned() {
  const count = useSessionCaptures((s) => s.captures.length);
  return (
    <PageScroll>
      <Pane title="Library" data-page="planned-workspace" data-workspace="library">
        <div className="flex max-w-prose flex-col gap-3 p-4">
          <PlannedNotice feature="Library: sessions and frames" requires="the daemon to serve sessions and frames (backend ask 8)" />
          <p className="text-base text-fg-secondary">
            {count === 0 ? "No captures from this browser session yet. " : `${count} ${count === 1 ? "capture" : "captures"} from this browser session. `}
            They appear in <Link to="/observe?panel=capture">Observe › Capture</Link>.
          </p>
        </div>
      </Pane>
    </PageScroll>
  );
}
