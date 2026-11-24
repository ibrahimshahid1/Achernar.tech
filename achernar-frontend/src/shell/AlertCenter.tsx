/*
 * The Alert Center (plan 4.7), opened from the header bell or the phone's
 * Alerts tab: a Radix Sheet (never HTML popover or showModal()).
 *
 * Lists everything not yet Cleared, most severe then newest, shelved ones
 * included with their expiry. Acknowledge; shelve for 15 min, 1 h or the
 * rest of the session (not Critical); the flood summary; and the classes
 * that are quiet on purpose, with the reason.
 */

import { Bell } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { StatusChip } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import {
  canShelve,
  selectAlertList,
  selectFlood,
  unacknowledgedCount,
  useAlertStore,
  type AlertLifecycle,
  type AlertListItem,
  type ShelfDuration,
} from "@/lib/alerts";
import { cn } from "@/lib/utils";
import { alertActionPath } from "./alertActions";
import { useOverlay, useShellUi } from "./shellUi";
import { localClock } from "./stop";
import { useAlertState } from "./useAlertState";

const LIFECYCLE_WORDS: Readonly<Record<AlertLifecycle, string>> = {
  "active-unacknowledged": "Active · not acknowledged",
  "active-acknowledged": "Active · acknowledged",
  "cleared-unacknowledged": "Cleared · not acknowledged",
  cleared: "Cleared",
};

const SHELF_CHOICES: ReadonlyArray<{ duration: ShelfDuration; label: string }> = [
  { duration: "15m", label: "15 min" },
  { duration: "1h", label: "1 h" },
  { duration: "session", label: "Rest of session" },
];

function shelfWords(item: AlertListItem): string | null {
  if (!item.shelf) return null;
  return item.shelf.until === null ? "Shelved for the rest of the session" : `Shelved until ${localClock(item.shelf.until)}`;
}

function AlertItem({ item, now, onNavigate }: { item: AlertListItem; now: number; onNavigate: (path: string) => void }) {
  const store = useAlertStore.getState();
  const acknowledgeable = item.state === "active-unacknowledged" || item.state === "cleared-unacknowledged";
  const shelf = shelfWords(item);
  return (
    <li data-slot="alert-item" data-level={item.severity} data-state={item.state} className="flex flex-col gap-1 border-b border-border-subtle px-3 py-2">
      <StatusChip level={item.severity} label={item.title} since={item.since} now={now} size="md" />
      <p className="text-sm break-words text-fg-secondary">{item.evidence}</p>
      <p className="text-xs text-fg-tertiary">
        {LIFECYCLE_WORDS[item.state]}
        {shelf ? ` · ${shelf}` : ""}
      </p>
      <div className="flex flex-wrap items-center gap-1 pt-0.5">
        {item.action && item.state !== "cleared-unacknowledged" ? (
          <Button type="button" variant="outline" size="sm" onClick={() => onNavigate(alertActionPath(item.action!.id))}>
            {item.action.label}
          </Button>
        ) : null}
        {acknowledgeable ? (
          <Button type="button" variant="outline" size="sm" onClick={() => store.acknowledge(item.key)}>
            Acknowledge
          </Button>
        ) : null}
        {item.shelf ? (
          <Button type="button" variant="ghost" size="sm" onClick={() => store.unshelve(item.key)}>
            Unshelve
          </Button>
        ) : canShelve(item) ? (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button type="button" variant="ghost" size="sm">Shelve…</Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start" className="w-auto">
              {SHELF_CHOICES.map((choice) => (
                <DropdownMenuItem key={choice.duration} onSelect={() => store.shelve(item.key, choice.duration)}>
                  {choice.label}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        ) : (
          <span className="text-xs text-fg-tertiary">Critical alerts cannot be shelved.</span>
        )}
      </div>
    </li>
  );
}

export function AlertCenter() {
  const overlay = useOverlay("alerts");
  const { state, now } = useAlertState();
  const navigate = useNavigate();
  const items = selectAlertList(state, now);
  const flood = selectFlood(state, now);
  const unacknowledged = unacknowledgedCount(state, now);

  const go = (path: string) => {
    useShellUi.getState().close("alerts");
    navigate(path);
  };

  return (
    <Sheet open={overlay.open} onOpenChange={overlay.onOpenChange}>
      <SheetContent side="right" className="w-full gap-0 sm:max-w-md" data-slot="alert-center">
        <SheetHeader className="gap-1 border-b border-border px-3 py-2 pr-12">
          <SheetTitle className="text-lg">Alerts</SheetTitle>
          <SheetDescription className="text-sm">
            {unacknowledged === 1 ? "1 not acknowledged" : `${unacknowledged} not acknowledged`}
          </SheetDescription>
        </SheetHeader>
        <div className="min-h-0 flex-1 overflow-y-auto">
          {flood ? (
            <div className="border-b border-border px-3 py-2">
              <StatusChip variant="banner" level={flood.severity} label={flood.title} detail={flood.evidence} size="md" />
            </div>
          ) : null}
          {items.length === 0 ? (
            <div className="flex flex-col items-center gap-1 px-3 py-8 text-center">
              <Bell aria-hidden="true" className="text-fg-tertiary" size={16} />
              <p className="text-base text-fg">No alerts.</p>
              <p className="text-sm text-fg-tertiary">Alerts appear here and as a banner above the workspace.</p>
            </div>
          ) : (
            <ul aria-label="Alerts" className="flex flex-col">
              {items.map((item) => <AlertItem key={item.key} item={item} now={now} onNavigate={go} />)}
            </ul>
          )}
          {state.suppressed.length > 0 ? (
            <section aria-labelledby="alerts-quiet" className="px-3 py-2">
              <h3 id="alerts-quiet" className="text-micro uppercase text-fg-secondary">Quiet on purpose</h3>
              <ul className="mt-1 flex flex-col gap-0.5">
                {state.suppressed.map((entry) => (
                  <li key={entry.class} className="text-sm text-fg-tertiary">{entry.text}</li>
                ))}
              </ul>
            </section>
          ) : null}
        </div>
        <div className={cn("flex items-center justify-end gap-1 border-t border-border px-3 py-2")}>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={unacknowledged === 0}
            onClick={() => useAlertStore.getState().acknowledgeAll()}
          >
            Acknowledge all
          </Button>
        </div>
      </SheetContent>
    </Sheet>
  );
}

export function AlertBell({ className }: { className?: string }) {
  const { state, now } = useAlertState();
  const count = unacknowledgedCount(state, now);
  return (
    <Button
      type="button"
      variant="ghost"
      data-slot="alert-bell"
      aria-label={count === 0 ? "Alerts, none" : `Alerts, ${count} not acknowledged`}
      onClick={() => useShellUi.getState().open("alerts")}
      className={cn("h-(--control-h) gap-1 px-1.5", className)}
    >
      <Bell aria-hidden="true" />
      {count > 0 ? <span className="font-mono text-sm text-fg">{count}</span> : null}
    </Button>
  );
}
