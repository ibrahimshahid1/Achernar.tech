/*
 * [Start live view] in the viewport (plan 6.1.12, "Connected, live view
 * off"). The same command as the Camera tab's: startLiveView with the
 * selected format index, gated by canStartLiveView, so both share one
 * lifecycle record and one duplicate block. Disabled with its reason as
 * visible text.
 */

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { StatusChip } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import { startLiveView } from "@/lib/camera/cameraSession";
import { canStartLiveView } from "@/lib/capabilities";
import { describe as describeRecord, useCommandStore } from "@/lib/commands/lifecycle";
import { useNow } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import type { ObserveCamera } from "../useObserveCamera";

export function LiveViewStart({ camera }: { camera: ObserveCamera }) {
  const client = useQueryClient();
  const now = useNow();
  const { ctx, selected } = camera;
  const [recordId, setRecordId] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const record = useCommandStore((s) => (recordId ? s.records[recordId] ?? null : null));
  const capability = canStartLiveView(ctx, selected.format);

  const start = (confirmed: boolean) => {
    if (!capability.ok || selected.index === null) return;
    const handle = startLiveView(client, ctx.camera?.connectionId ?? null, selected.index, { confirmed });
    setConfirming(false);
    if (handle.ok) setRecordId(handle.id);
    else if (handle.reason === "confirm-after-indeterminate") {
      setRecordId(handle.blockingId);
      setConfirming(true);
    } else setRecordId(handle.blockingId);
  };

  const display = record ? describeRecord(record, { actionLabel: "Start live view", now }) : null;
  const format = selected.format;

  return (
    <div className="flex flex-col items-center gap-1.5">
      <Button type="button" variant="default" disabled={!capability.ok} onClick={() => start(false)} className={cn("px-3", FOCUS_RING)}>
        Start live view
      </Button>
      {!capability.ok ? <p className="max-w-80 text-sm text-well-fg-muted">{capability.reason}</p> : null}
      {capability.ok && format ? (
        <p className="text-sm text-well-fg-muted">{`${format.format} · ${format.width}×${format.height} · change it in the Camera tab`}</p>
      ) : null}
      {display ? (
        <div className="flex max-w-96 flex-col items-center gap-0.5 text-center">
          <StatusChip level={display.level} label={display.label} />
          {display.plain ? <p className="text-sm text-well-fg">{display.plain}</p> : null}
          {display.detail ? <p className="font-mono text-xs text-well-fg-muted">{display.detail}</p> : null}
        </div>
      ) : null}
      {confirming ? (
        <div className="flex flex-col items-center gap-1">
          <p className="text-sm text-well-fg">The last request may still have run. Send it again?</p>
          <Button type="button" variant="outline" onClick={() => start(true)} className={FOCUS_RING}>
            Send again
          </Button>
        </div>
      ) : null}
    </div>
  );
}
