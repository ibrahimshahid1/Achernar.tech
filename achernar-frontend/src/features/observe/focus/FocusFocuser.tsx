import { useState } from "react";
import { CommandButton, PanelHeader, StatusChip } from "@/components/instrument";
import { Input } from "@/components/ui/input";
import { canAbort } from "@/lib/capabilities";
import { formatNumber } from "@/lib/format";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { moveCapability, trustedPosition } from "./useFocusJog";

const STEPS = [-100, -10, 10, 100];

export function FocusFocuser() {
  const ctx = useCapabilityContext();
  const focuser = ctx.status?.focuser;
  const [target, setTarget] = useState("");
  const value = target.trim() === "" ? Number.NaN : Number(target);
  return (
    <>
      <PanelHeader title="Focuser" headingLevel={3} />
      <div className="grid gap-2 p-2">
        {!ctx.status ? (
          <StatusChip level="unknown" label="Focuser state unknown" />
        ) : !focuser?.connected ? (
          <StatusChip level="off" label="No focuser connected" />
        ) : (
          <>
            <StatusChip
              level={focuser.moving ? "active" : focuser.moving === false ? "standby" : "unknown"}
              label={
                focuser.moving
                  ? "Moving"
                  : focuser.settling
                    ? "Settling"
                    : focuser.moving === false
                      ? "Idle"
                      : "Motion state unknown"
              }
            />
            <p className="font-mono text-sm">Position · {formatNumber(trustedPosition(focuser))} steps</p>
            <p className="text-sm text-fg-secondary">
              Travel · {focuser.max_range != null ? "0–" + formatNumber(focuser.max_range) + " steps" : "—"}
            </p>
            <div className="grid grid-cols-2 gap-2" role="group" aria-label="Focuser steps">
              {STEPS.map((steps) => (
                <CommandButton
                  key={steps}
                  action="focuser.move_relative"
                  label={formatNumber(steps, { signed: true }) + " steps"}
                  showStatus={steps === STEPS[0]}
                  capability={moveCapability(ctx, "relative", steps)}
                  payload={{ steps }}
                />
              ))}
            </div>
            {focuser.absolute && (
              <>
                <label className="grid gap-1 text-sm">
                  Absolute position (steps)
                  <Input
                    type="number"
                    min={0}
                    max={focuser.max_range ?? undefined}
                    step={1}
                    value={target}
                    onChange={(event) => setTarget(event.target.value)}
                  />
                </label>
                <CommandButton
                  action="focuser.move_absolute"
                  label="Move to position"
                  payload={{ position: value }}
                  capability={moveCapability(ctx, "absolute", value)}
                />
              </>
            )}
          </>
        )}
        {(!ctx.status || focuser?.connected) && (
          <CommandButton
            action="focuser.abort"
            label="Abort focuser"
            capability={canAbort(ctx, "focuser")}
            variant="destructive"
          />
        )}
      </div>
    </>
  );
}
