import { useState } from "react";
import { CommandButton, latestRecord } from "@/components/instrument";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogTitle, DialogHeader, DialogDescription } from "@/components/ui/dialog";
import { useOverlay } from "@/shell/shellUi";
import { estopSummary } from "@/lib/equipmentView";
import { useCommandStore } from "@/lib/commands/lifecycle";
import type { EstopReport } from "@/api/achernar";

export function EmergencyStop() {
  const [exposure, setExposure] = useState(false);
  const report = useCommandStore((s) => latestRecord(s, ["equipment.estop"], "rig", 0));
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-3">
      <label className="flex items-center gap-2 text-sm">
        <Checkbox checked={exposure} onCheckedChange={(v) => setExposure(v === true)} />
        Also abort the exposure
      </label>
      <CommandButton
        action="equipment.estop"
        label="E-stop"
        variant="destructive"
        payload={{ abort_exposure: exposure }}
        onSettled={() => setExposure(false)}
        statusSince={0}
      />
      {report?.result && (report.result.status === "stopped" || report.result.status === "partial") && (
        <span role="status" className="max-w-md text-sm wrap-anywhere">
          Last request · {new Date(report.createdAt).toLocaleTimeString()} ·{" "}
          {estopSummary(report.result as unknown as EstopReport)}
        </span>
      )}
    </div>
  );
}
export default function EmergencyDialog() {
  const overlay = useOverlay("estop");
  return (
    <Dialog {...overlay}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Emergency stop</DialogTitle>
          <DialogDescription>
            Request a stop on all devices and block automatic resumption. Only an open bulb exposure can be cut short.
          </DialogDescription>
        </DialogHeader>
        <EmergencyStop />
      </DialogContent>
    </Dialog>
  );
}
