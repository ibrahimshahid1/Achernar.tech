/*
 * Stop motion (plans 3.9 and 5.4): 32 px header visual, 48 px touch
 * target, octagon icon plus "Stop". Its accessible name names the scope, "Stop motion
 * (mount, focuser, autofocus)" (plan 4.4). Disabled only with "No motion
 * devices connected", decided from the last known status, never from
 * freshness (stop.ts). A 2 px outline with a 600-weight label that inverts
 * only while pressed (plan 3.4).
 *
 * Esc never stops hardware; Ctrl/Cmd+. does, from anywhere (useGlobalShortcuts).
 */

import { OctagonX } from "lucide-react";
import { useId } from "react";
import { FOCUS_RING } from "@/components/instrument/tones";
import { ariaKeyShortcuts } from "@/lib/keyboard/shortcuts";
import { cn } from "@/lib/utils";
import { STOP_HELP, STOP_LABEL, sendStopMotion, useStopDecision } from "./stop";

export interface StopMotionButtonProps {
  /** Header keeps the 32 px visual. Floating uses a 48 px visual in immersive mode. */
  variant?: "header" | "floating";
  /** Show the disabled reason as visible text next to the button. */
  showReason?: boolean;
  className?: string;
}

export function StopMotionButton({ variant = "header", showReason = true, className }: StopMotionButtonProps) {
  const decision = useStopDecision();
  const reasonId = useId();
  const helpId = useId();
  const disabled = !decision.enabled;
  return (
    <span data-slot="stop-motion-group" className={cn("inline-flex shrink-0 items-center gap-1.5", className)}>
      <button
        type="button"
        data-slot="stop-motion"
        aria-label={STOP_LABEL}
        aria-keyshortcuts={ariaKeyShortcuts("Mod+.")}
        aria-disabled={disabled || undefined}
        aria-describedby={disabled ? `${reasonId} ${helpId}` : helpId}
        onClick={() => {
          if (!disabled) sendStopMotion();
        }}
        className={cn(
          "group/stop relative inline-flex shrink-0 items-center justify-center rounded-sm select-none",
          variant === "header"
            ? "h-8 after:absolute after:-inset-x-1 after:-inset-y-1.5 pointer-coarse:h-12 pointer-coarse:after:content-none"
            : "h-12",
          disabled && "cursor-not-allowed",
          FOCUS_RING,
        )}
      >
        <span className={cn(
          "pointer-events-none inline-flex items-center justify-center gap-1 rounded-sm border-2 font-semibold",
          variant === "header" ? "h-8 px-2 text-base" : "h-12 px-3 text-lg",
          disabled
            ? "border-border text-fg-disabled"
            : "border-fg bg-background text-fg group-hover/stop:bg-surface-3 group-active/stop:bg-fg group-active/stop:text-fg-inverse",
        )}>
          <OctagonX aria-hidden="true" size={variant === "header" ? 16 : 20} strokeWidth={2} />
          <span>Stop</span>
        </span>
      </button>
      <span id={helpId} className="sr-only">{STOP_HELP}</span>
      {disabled ? (
        <span
          id={reasonId}
          data-slot="stop-motion-reason"
          className={cn("text-xs leading-4 text-fg-tertiary", showReason ? "max-w-32 xl:max-w-none" : "sr-only")}
        >
          {decision.reason}
        </span>
      ) : null}
    </span>
  );
}
