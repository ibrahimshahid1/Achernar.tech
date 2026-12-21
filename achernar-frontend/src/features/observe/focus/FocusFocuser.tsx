import { useState } from "react";
import { CommandButton, PanelHeader, StatusChip } from "@/components/instrument";
import { NumericInput } from "@/components/instrument/NumericInput";
import { runAction } from "@/lib/commands/runner";
import { FOCUS_RING } from "@/components/instrument/tones";
import { usePrefs } from "@/lib/theme/prefs";
import { cn } from "@/lib/utils";
import { focusJogSteps } from "../keys";
import { canAbort } from "@/lib/capabilities";
import { formatNumber } from "@/lib/format";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { moveCapability, trustedPosition } from "./focusMoves";

const STEPS = [-100, -10, 10, 100];

export function FocusFocuser() {
  const ctx = useCapabilityContext();
  const focuser = ctx.status?.focuser;
  const keyboardEnabled = usePrefs((s) => s.characterShortcuts) && !!focuser?.connected;
  const [target, setTarget] = useState("");
  const value = target.trim() === "" ? Number.NaN : Number(target);
  return (
    <section
      aria-label="Focuser controls"
      tabIndex={keyboardEnabled ? 0 : undefined}
      aria-keyshortcuts={keyboardEnabled ? "J K Shift+J Shift+K" : undefined}
      className={cn(FOCUS_RING, "focus-visible:-outline-offset-2")}
      onKeyDown={(event) => {
        if (event.defaultPrevented || !event.currentTarget.contains(event.target as Node)) return;
        const steps = focusJogSteps(event, keyboardEnabled);
        if (steps === null) return;
        event.preventDefault();
        if (moveCapability(ctx, "relative", steps).ok) runAction("focuser.move_relative", { payload: { steps } });
      }}
    >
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
                  <NumericInput
                    label="Absolute position (steps)"
                    min={0}
                    max={focuser.max_range ?? undefined}
                    step={1}
                    value={target}
                    onValueChange={setTarget}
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
    </section>
  );
}
