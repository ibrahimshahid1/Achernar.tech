/*
 * The Night toggle (plan 3.13, 3.4, 5.7): icon and label, Shift+N.
 *
 * - Outside Night a press enters it. Inside, the first press shows "Press
 *   again to leave Night" and a second press within 3 s leaves.
 * - A 1 s long press resets the dimmer to 40%, blind (it works at any
 *   brightness, so a dimmer set too low can always be recovered).
 */

import { Moon } from "lucide-react";
import { useEffect, useRef } from "react";
import { Button } from "@/components/ui/button";
import { ariaKeyShortcuts } from "@/lib/keyboard/shortcuts";
import { usePrefs } from "@/lib/theme/prefs";
import { cn } from "@/lib/utils";
import { pressNight, resetNightDimmer } from "./shellUi";

export const LONG_PRESS_MS = 1000;

export function NightToggle({ labelClassName, className }: { labelClassName?: string; className?: string }) {
  const night = usePrefs((s) => s.theme === "night");
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const longPressed = useRef(false);

  const cancel = () => {
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = null;
  };
  useEffect(() => cancel, []);

  return (
    <Button
      type="button"
      variant="ghost"
      data-slot="night-toggle"
      aria-pressed={night}
      aria-keyshortcuts={ariaKeyShortcuts("Shift+N")}
      aria-label="Night"
      className={cn("h-(--control-h) gap-1 px-1.5", className)}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        longPressed.current = false;
        cancel();
        timer.current = setTimeout(() => {
          timer.current = null;
          longPressed.current = true;
          resetNightDimmer();
        }, LONG_PRESS_MS);
      }}
      onPointerUp={cancel}
      onPointerLeave={cancel}
      onPointerCancel={cancel}
      onContextMenu={(event) => event.preventDefault()}
      onClick={() => {
        if (longPressed.current) {
          longPressed.current = false;
          return;
        }
        pressNight();
      }}
    >
      <Moon aria-hidden="true" />
      <span className={labelClassName}>Night</span>
    </Button>
  );
}
