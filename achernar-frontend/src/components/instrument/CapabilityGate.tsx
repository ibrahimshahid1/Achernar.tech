/*
 * CapabilityGate (redesign plan 4.8 "Disabled with a reason", 7.2).
 *
 * Wraps one control. When the capability holds, the control renders as is.
 * When it does not, the control is disabled and the predicate's reason is
 * written under it as visible text, linked with aria-describedby. A tooltip
 * may repeat the reason elsewhere; it never replaces it, and title= is banned.
 *
 * `mode="hide"` removes the control instead. Plan 7.2 keeps it for hardware
 * classes the rig does not have; everything else stays visible and disabled.
 *
 * The child is either one element that takes `disabled` and
 * `aria-describedby` (a Button), or a render function for controls whose
 * disabled state lives elsewhere (a Radix Select root and its trigger).
 */

import { cloneElement, isValidElement, useId, type ReactElement, type ReactNode } from "react";
import type { Capability } from "@/lib/capabilities";
import { cn } from "@/lib/utils";

export type CapabilityPredicate = Capability | (() => Capability);

export interface GateState {
  disabled: boolean;
  /** The visible reason, or null while the capability holds. */
  reason: string | null;
  /** The reason element's id, for aria-describedby; undefined while enabled. */
  reasonId: string | undefined;
}

type GateableElement = ReactElement<{ disabled?: boolean; "aria-describedby"?: string }>;

export interface CapabilityGateProps {
  requires: CapabilityPredicate;
  mode?: "disable" | "hide";
  children: GateableElement | ((state: GateState) => ReactNode);
  className?: string;
}

function resolveCapability(requires: CapabilityPredicate): Capability {
  return typeof requires === "function" ? requires() : requires;
}

export function CapabilityGate({ requires, mode = "disable", children, className }: CapabilityGateProps) {
  const reasonId = useId();
  const capability = resolveCapability(requires);
  if (!capability.ok && mode === "hide") return null;

  const reason = capability.ok ? null : capability.reason;
  const state: GateState = { disabled: reason !== null, reason, reasonId: reason !== null ? reasonId : undefined };

  let control: ReactNode;
  if (typeof children === "function") {
    control = children(state);
  } else if (reason !== null && isValidElement(children)) {
    const described = [children.props["aria-describedby"], reasonId].filter(Boolean).join(" ");
    control = cloneElement(children, { disabled: true, "aria-describedby": described });
  } else {
    control = children;
  }

  return (
    <div
      data-slot="capability-gate"
      data-disabled={reason !== null || undefined}
      className={cn("flex min-w-0 flex-col items-start gap-0.5", className)}
    >
      {control}
      {reason !== null ? (
        <p id={reasonId} data-slot="disabled-reason" className="text-xs text-fg-tertiary">
          {reason}
        </p>
      ) : null}
    </div>
  );
}
