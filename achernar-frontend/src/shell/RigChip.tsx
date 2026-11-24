/*
 * The rig chip (plan 5.4 item 3): the daemon and the transport, a neutral
 * label, not a status. In relay mode its menu will list daemons and pass
 * `daemon_id` (M7); until then it only names what this page talks to.
 */

import { useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { currentCommandTransport } from "@/lib/capabilities";
import { rigTransport } from "./statusViews";
import { measurementsSocketUrl } from "./useAlertFeed";

export function RigChip({ compact = false, className }: { compact?: boolean; className?: string }) {
  const transport = rigTransport(currentCommandTransport(), measurementsSocketUrl(), compact);
  const name = useStatusStore((s) => s.lastGood?.daemon_id ?? s.lastGood?.hardware_id ?? null);
  return (
    <span
      data-slot="rig-chip"
      className={cn("inline-flex min-w-0 items-center gap-1 rounded-sm border border-border px-1.5 text-sm leading-5 text-fg-secondary", className)}
    >
      <span className="sr-only">Rig: </span>
      {!compact && name ? <span className="min-w-0 truncate text-fg">{name}</span> : null}
      {!compact && name ? <span aria-hidden="true">·</span> : null}
      <span className="min-w-0 truncate">{transport}</span>
    </span>
  );
}
