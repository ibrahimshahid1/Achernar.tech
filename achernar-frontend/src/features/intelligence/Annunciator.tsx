import { useEffect, useRef } from "react";
import { Pane } from "@/components/instrument/Pane";
import { recordSessionEvent, useSessionEvents } from "@/features/observe/history/activityModel";
import { cn } from "@/lib/utils";
import { SUBSYSTEMS, type AutomationCell, type Subsystem } from "./automationModel";

const MODE_CHANGE_ACTION = "Automation mode";
const MODE_HIGHLIGHT_MS = 10_000;
let eventSequence = 0;
const DEVICE: Record<Subsystem, string> = {
  Focus: "focuser",
  Exposure: "camera",
  Pointing: "mount",
  "Cloud / safety": "safety_monitor",
  Guiding: "guider",
  Filter: "filter_wheel",
};
const EMPTY: AutomationCell = { label: "—" };

type ModeRow = Record<Subsystem, AutomationCell>;

function Cell({ cell, styling, changed }: { cell: AutomationCell; styling: string; changed?: boolean }) {
  const empty = cell.label === "—" || cell.label === "none active";
  return (
    <div className={cn("min-w-0 p-1 text-sm wrap-anywhere", changed && "outline-2 -outline-offset-2 outline-ring")}>
      <div className={cn("px-1.5 py-1", empty ? "text-fg-secondary" : styling)}>
        <p className="font-medium">{cell.label}</p>
        {cell.detail && <p className="text-xs text-fg-secondary">{cell.detail}</p>}
      </div>
    </div>
  );
}

interface AnnunciatorProps {
  now: number;
  rig: string;
  engaged: ModeRow;
  advisory: AutomationCell;
  fqe: AutomationCell;
  coc: AutomationCell;
}

export function Annunciator({ now, rig, engaged, advisory, fqe, coc }: AnnunciatorProps) {
  const previous = useRef<{ rig: string; modes: ModeRow } | null>(null);
  const events = useSessionEvents((s) => s.rows);
  useEffect(() => {
    const before = previous.current;
    previous.current = { rig, modes: engaged };
    if (!before || before.rig !== rig) return;
    for (const area of SUBSYSTEMS) {
      const prior = before.modes[area].label;
      const next = engaged[area].label;
      if (prior === next) continue;
      recordSessionEvent({
        id: `automation:${rig}:${area}:${now}:${++eventSequence}`,
        at: now,
        source: "Interface",
        device: DEVICE[area],
        action: MODE_CHANGE_ACTION,
        level: next === "Unknown" ? "unknown" : "standby",
        label: `${area} · ${next}`,
        detail: `${prior} → ${next}`,
      });
    }
  }, [engaged, now, rig]);
  const changed = (area: Subsystem) =>
    events.some(
      (event) =>
        event.action === MODE_CHANGE_ACTION &&
        event.id.startsWith(`automation:${rig}:${area}:`) &&
        now >= event.at &&
        now - event.at < MODE_HIGHLIGHT_MS,
    );
  return (
    <Pane title="Automation annunciator" id="automation" bodyClassName="p-2">
      <div
        className="grid grid-cols-1 divide-y divide-border-subtle md:grid-cols-[minmax(5rem,0.7fr)_repeat(3,minmax(0,1fr))] md:divide-y-0"
        role="table"
        aria-label="Automation by subsystem"
      >
        <div className="sr-only md:contents" role="row">
          {["Subsystem", "Engaged", "Advisory", "Shadow"].map((title) => (
            <div key={title} className="px-2 py-1 text-xs uppercase text-fg-secondary" role="columnheader">
              {title}
            </div>
          ))}
        </div>
        {SUBSYSTEMS.map((area) => (
          <div key={area} className="grid min-w-0 grid-cols-3 gap-x-1 py-1 md:contents" role="row">
            <div
              className="col-span-3 border-b border-border-subtle px-2 py-1 font-medium md:col-span-1"
              role="rowheader"
            >
              {area}
            </div>
            <div className="min-w-0 md:border-b md:border-border-subtle" role="cell">
              <p className="px-2 pt-1 text-xs text-fg-secondary md:hidden">Engaged</p>
              <Cell cell={engaged[area]} styling="border border-border-strong bg-surface-3" changed={changed(area)} />
            </div>
            <div className="min-w-0 md:border-b md:border-border-subtle" role="cell">
              <p className="px-2 pt-1 text-xs text-fg-secondary md:hidden">Advisory</p>
              <Cell cell={area === "Focus" ? advisory : EMPTY} styling="border border-border-strong" />
            </div>
            <div className="min-w-0 md:border-b md:border-border-subtle" role="cell">
              <p className="px-2 pt-1 text-xs text-fg-secondary md:hidden">Shadow</p>
              <Cell
                cell={area === "Focus" ? fqe : area === "Cloud / safety" ? coc : EMPTY}
                styling="border border-dashed border-border-strong"
              />
            </div>
          </div>
        ))}
      </div>
    </Pane>
  );
}
