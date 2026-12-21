import { lazy, Suspense } from "react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { currentCommandTransport } from "@/lib/capabilities";
import { relayInterlockApplies, selectedRelayDaemonId, useRelayControl } from "@/lib/relaySession";
import { rigTransport } from "./statusViews";
import { measurementsSocketUrl } from "./useAlertFeed";

const RelayRigChoice = lazy(() => import("./RelayRigChoice"));

export function RigChip({ compact = false, className }: { compact?: boolean; className?: string }) {
  const mode = currentCommandTransport();
  const transport = rigTransport(mode, measurementsSocketUrl(), compact);
  const name = useStatusStore((s) => s.lastGood?.hardware_id ?? s.lastGood?.daemon_id ?? null);
  const controlEnabled = useRelayControl((s) => s.enabled);
  const label = (
    <>
      <span className="sr-only">Rig: </span>
      {!compact && (name || selectedRelayDaemonId()) ? <span className="min-w-0 truncate text-fg">{name || "Selected rig"} ·</span> : null}
      <span className="min-w-0 truncate">{transport}</span>
      {relayInterlockApplies() ? <span className="shrink-0 text-fg">· {controlEnabled ? "Control enabled" : "View only"}</span> : null}
    </>
  );
  const classes = cn("inline-flex min-w-0 items-center gap-1 rounded-sm border border-border px-1.5 text-sm leading-5 text-fg-secondary", className);
  if (mode !== "relay") return <span data-slot="rig-chip" className={classes}>{label}</span>;

  return (
    <Popover>
      <PopoverTrigger type="button" data-slot="rig-chip" aria-label={`Select relay rig · ${controlEnabled || !relayInterlockApplies() ? "Control enabled" : "View only"}`} className={cn(classes, "min-h-hit hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring")}>
        {label}
      </PopoverTrigger>
      <PopoverContent align="start" aria-label="Select relay rig" className="max-h-[min(22rem,60dvh)] w-72 max-w-[calc(100dvw-1rem)] overflow-y-auto">
        <Suspense fallback={<p role="status" className="text-sm text-fg-secondary">Loading relay rigs…</p>}>
          <RelayRigChoice />
        </Suspense>
      </PopoverContent>
    </Popover>
  );
}
