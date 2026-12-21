/*
 * The link chip (plan 4.3, 5.4 item 6): mapDaemonLink in the plan's words,
 * with the details in a Radix Popover (never the HTML popover attribute).
 */

import { useShallow } from "zustand/react/shallow";
import { KeyValueList, StatusChip, StatusGlyph } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { formatAgo, NO_DATA } from "@/lib/format";
import { statusText } from "@/lib/status/statusView";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { measurementsSocketUrl } from "./useAlertFeed";
import { useLinkView, useRigTransport } from "./useShellStatus";

export function LinkDetails() {
  const view = useLinkView();
  const transport = useRigTransport();
  const { now, fetchedAt, lastGood } = useStatusStore(useShallow((s) => ({ now: s.now, fetchedAt: s.fetchedAt, lastGood: s.lastGood })));
  return (
    <div className="flex flex-col gap-2">
      <StatusChip {...view} size="md" />
      <KeyValueList
        dense
        aria-label="Link details"
        rows={[
          { id: "transport", key: "Transport", value: transport },
          { id: "last", key: "Last status", value: fetchedAt > 0 ? formatAgo(now - fetchedAt) : NO_DATA },
          { id: "daemon", key: "Daemon", value: lastGood?.daemon_id ?? lastGood?.hardware_id ?? NO_DATA },
          { id: "measurements", key: "Measurements", value: measurementsSocketUrl() === null ? "Not reachable over the relay" : "Direct" },
        ]}
      />
    </div>
  );
}

/** `compact`: the phone header's form, glyph plus the label in text-sm. */
export function LinkChip({ compact = false }: { compact?: boolean }) {
  const view = useLinkView();
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          data-slot="link-chip"
          data-level={view.level}
          aria-label={`Daemon link: ${statusText(view)}`}
          className={cn("inline-flex min-h-(--hit-min) shrink-0 items-center rounded-sm px-1 hover:bg-surface-2 pointer-coarse:justify-center", FOCUS_RING)}
        >
          {compact ? (
            <span className="inline-flex items-center gap-1 text-sm text-fg">
              <StatusGlyph level={view.level} />
              <span className="pointer-coarse:hidden">{view.label}</span>
            </span>
          ) : (
            <StatusChip {...view} size="md" className="pointer-events-none" />
          )}
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80">
        <LinkDetails />
      </PopoverContent>
    </Popover>
  );
}
