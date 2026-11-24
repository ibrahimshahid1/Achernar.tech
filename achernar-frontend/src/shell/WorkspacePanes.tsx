/*
 * Workspaces that are not built yet (plan 5.1, 5.2, 8.2), and the two
 * Planned entries. They say what moves there and when, and offer the legacy
 * console in the meantime; they never show sample content (plan 1.2).
 */

import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { PlannedNotice, Pane, StatusChip } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { cn } from "@/lib/utils";
import { equipmentKindLabel } from "./workspaces";

/** A workspace page body: scrolls inside itself; the document never scrolls (plan 6.0). */
export function PageScroll({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div data-slot="page-scroll" className={cn("h-full overflow-y-auto", className)}>
      <div className="mx-auto flex max-w-3xl flex-col gap-px bg-border sm:my-4 sm:border sm:border-border">{children}</div>
    </div>
  );
}

export type NotYetMigratedId = "overview" | "equipment" | "intelligence" | "diagnostics";

const NOT_YET: Readonly<Record<NotYetMigratedId, { title: string; moves: string; when: string; meanwhile: string; observe?: boolean }>> = {
  overview: {
    title: "Overview",
    moves: "what is happening on the rig and whether anything is wrong: the link, each device, active alerts and this session's captures, at a glance.",
    when: "Planned for milestone M6. Until then, / opens Observe.",
    meanwhile: "Live view and camera control are in Observe. Devices are still connected in the legacy console.",
    observe: true,
  },
  equipment: {
    title: "Equipment",
    moves: "the rig list, device discovery, adding and connecting devices, device details, and mount and focuser controls.",
    when: "Planned for milestone M5.",
    meanwhile: "Connect, disconnect and control devices in the legacy console.",
  },
  intelligence: {
    title: "Intelligence",
    moves: "the automation annunciator, the autonomy ladder, model states, COC cloud validation and the drift advisory (Automation & models).",
    when: "Planned for milestone M7.",
    meanwhile: "COC cloud validation is in the legacy console.",
  },
  diagnostics: {
    title: "Diagnostics",
    moves: "the link and clock, drivers, the command registry, the preview pipeline, the activity log export and desktop daemon control.",
    when: "Planned for milestone M7.",
    meanwhile: "Command results are in the legacy console.",
  },
};

export function NotYetMigrated({ id, kind }: { id: NotYetMigratedId; kind?: string }) {
  const copy = NOT_YET[id];
  const device = id === "equipment" ? equipmentKindLabel(kind) ?? kind ?? null : null;
  return (
    <PageScroll>
      <Pane title={device ? `${copy.title} › ${device}` : copy.title} data-page="not-yet-migrated" data-workspace={id}>
        <div className="flex max-w-prose flex-col gap-3 p-4 text-base">
          <StatusChip level="not-configured" label="Not built yet" size="md" />
          <p className="text-fg">
            {device ? `Device details for the ${device.toLowerCase()} move here, with ` : `${copy.title} moves here: `}
            {copy.moves}
          </p>
          <p className="text-fg-secondary">{copy.when}</p>
          <p className="text-fg-secondary">{copy.meanwhile}</p>
          <div className="flex flex-wrap gap-2">
            <Button asChild variant="outline">
              <Link to="/legacy">Open legacy console</Link>
            </Button>
            {copy.observe ? (
              <Button asChild variant="outline">
                <Link to="/observe">Open Observe</Link>
              </Button>
            ) : null}
          </div>
        </div>
      </Pane>
    </PageScroll>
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
