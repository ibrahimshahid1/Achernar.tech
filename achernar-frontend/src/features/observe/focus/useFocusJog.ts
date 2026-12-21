import { commandGate, type Capability, type CapabilityContext } from "@/lib/capabilities";
import { runAction } from "@/lib/commands/runner";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import type { FocuserBlock } from "@/types/achernar";

const OK: Capability = { ok: true };
const unavailable = (reason: string): Capability => ({ ok: false, reason });

export function trustedPosition(focuser: FocuserBlock) {
  if (!focuser.absolute && focuser.position_source !== "device" && focuser.position_source !== "emulated") return null;
  return focuser.position;
}

export function moveCapability(ctx: CapabilityContext, kind: "relative" | "absolute", value: number): Capability {
  const action = kind === "relative" ? "focuser.move_relative" : "focuser.move_absolute";
  const gate = commandGate(ctx, action);
  if (!gate.ok) return gate;
  const focuser = ctx.status?.focuser;
  if (!focuser?.connected) return unavailable("No focuser connected");
  const busy = ctx.status?.busy;
  if (busy?.exposing || busy?.autofocus || busy?.filter_changing || ctx.camera?.exposing) {
    return unavailable("Another operation owns the focuser. Wait for it to finish.");
  }
  if (ctx.inFlight.some((cmd) => cmd.action === "focus.run" || cmd.target === "focuser")) {
    return unavailable("Waiting for the previous focus command.");
  }
  if (typeof focuser.moving !== "boolean") return unavailable("Motion state unknown");
  if (focuser.moving || focuser.settling) return unavailable("Wait for the focuser to settle.");
  if (focuser.temp_comp) return unavailable("Turn off temperature compensation in Equipment before moving.");
  const position = trustedPosition(focuser);
  if (kind === "absolute" && (!focuser.absolute || position === null)) return unavailable("Absolute position unknown");
  if (!Number.isSafeInteger(value)) return unavailable("Enter a whole number of steps.");
  const delta = kind === "relative" ? value : value - position!;
  const end = kind === "relative" ? (position === null ? null : position + value) : value;
  if (end !== null && (end < 0 || (focuser.max_range != null && end > focuser.max_range))) {
    return unavailable("Outside focuser travel range.");
  }
  if (focuser.max_increment != null && Math.abs(delta) > focuser.max_increment) {
    return unavailable("Move exceeds the focuser's maximum increment.");
  }
  return OK;
}

export function useFocusJog() {
  const ctx = useCapabilityContext();
  return (steps: number) => {
    if (moveCapability(ctx, "relative", steps).ok) {
      runAction("focuser.move_relative", { payload: { steps } });
    }
  };
}
