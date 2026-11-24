/*
 * The latched Stop banner (plan 5.4 item 12): "Stop sent 23:42:10 · mount:
 * accepted · focuser: accepted. Motion resumes only on a new command."
 * Built from the records' lifecycle words as they settle; it stays until
 * the operator acknowledges it. There is no auto-restart.
 */

import { Button } from "@/components/ui/button";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { BannerRow } from "./Banner";
import { STOP_HELP, stopBanner, useStopLatch } from "./stop";

export function StoppedBanner() {
  const latch = useStopLatch((s) => s.latch);
  const acknowledge = useStopLatch((s) => s.acknowledge);
  const records = useCommandStore((s) => s.records);
  if (!latch) return null;
  const view = stopBanner(latch, records);
  return (
    <BannerRow
      kind="stop"
      level={view.level}
      title={view.title}
      detail={view.detail ? `${view.detail} ${STOP_HELP}` : STOP_HELP}
      actions={
        <Button type="button" variant="outline" size="sm" onClick={acknowledge}>
          Acknowledge
        </Button>
      }
    />
  );
}
