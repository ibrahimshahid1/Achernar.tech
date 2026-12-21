import type { FocusDriftResponse } from "@/api/achernar";
import type { CocStatus } from "@/api/coc";
import type { SharedObservation } from "@/lib/telemetry/visionObservation";
import type { EquipmentState } from "@/types/achernar";
import type { useFocusRunStatus } from "@/features/observe/focus/useFocusRunStatus";

export const SUBSYSTEMS = ["Focus", "Exposure", "Pointing", "Cloud / safety", "Guiding", "Filter"] as const;
export type Subsystem = (typeof SUBSYSTEMS)[number];

export interface AutomationCell {
  label: string;
  detail?: string;
}

type FocusState = Pick<ReturnType<typeof useFocusRunStatus>, "phase" | "reason" | "startedAt" | "run">;

const UNKNOWN: AutomationCell = { label: "Unknown" };
const MANUAL: AutomationCell = { label: "MANUAL" };
const EMPTY: AutomationCell = { label: "—" };

export function engagedModes(data: EquipmentState | undefined, focus: FocusState): Record<Subsystem, AutomationCell> {
  const active = focus.phase === "running" && focus.run;
  const activeMode = active
    ? { label: "CLASSICAL AF", detail: active.abortRequested ? "Abort requested" : active.state }
    : null;
  if (!data) {
    return {
      Focus: activeMode ?? UNKNOWN,
      Exposure: UNKNOWN,
      Pointing: UNKNOWN,
      "Cloud / safety": UNKNOWN,
      Guiding: UNKNOWN,
      Filter: UNKNOWN,
    };
  }
  let focusMode: AutomationCell;
  if (activeMode) {
    focusMode = activeMode;
  } else if (focus.phase === "running" && focus.startedAt != null && data.busy?.autofocus === true) {
    focusMode = { label: "CLASSICAL AF" };
  } else if (data.busy?.autofocus === true || focus.phase === "running") {
    focusMode = { label: "Unknown", detail: "A sweep may be running from another client." };
  } else if (!data.focuser?.connected || focus.phase === "ready") {
    focusMode = MANUAL;
  } else {
    focusMode = { label: "Unknown", detail: focus.reason };
  }
  const guide = data.guiding ?? data.guider;
  return {
    Focus: focusMode,
    Exposure: MANUAL,
    Pointing: MANUAL,
    "Cloud / safety":
      data.safety?.state === "unsafe"
        ? { label: "SAFETY HOLD", detail: "The daemon safety gate reports unsafe conditions." }
        : MANUAL,
    Guiding: guide?.connected && guide.state === "guiding" ? { label: "PHD2", detail: "Guiding" } : EMPTY,
    Filter: data.filter_wheel?.connected ? MANUAL : EMPTY,
  };
}

export function focusAdvisory(drift: FocusDriftResponse | undefined): AutomationCell {
  if (drift?.status !== "ok" || drift.refocus_recommended == null) return { label: "none active" };
  return { label: drift.refocus_recommended ? "Refocus advised" : "No refocus advised" };
}

export function shadowModels(coc: CocStatus | undefined, observation: SharedObservation | null) {
  const cloud =
    coc?.shadow_only === true && coc.models.some((model) => model.loaded)
      ? { label: "COC · research", detail: coc.enabled ? "Inference enabled" : "Inference disabled" }
      : EMPTY;
  const focus = observation?.fqeHfrPx != null ? { label: "FQE", detail: "Shadow evaluation" } : EMPTY;
  return { cloud, focus };
}
