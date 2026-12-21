import { Bell } from "lucide-react";
import { Button } from "@/components/ui/button";
import { unacknowledgedCount } from "@/lib/alerts";
import { cn } from "@/lib/utils";
import { useShellUi } from "./shellUi";
import { useAlertState } from "./useAlertState";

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
