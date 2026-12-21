import { describe, expect, it } from "vitest";
import { engagedModes, focusAdvisory, shadowModels } from "./automationModel";
import type { EquipmentState } from "@/types/achernar";
import { mapSharedObservation } from "@/lib/telemetry/visionObservation";
import { daemonObservation } from "@/lib/telemetry/visionObservation.fixtures";

const connected: EquipmentState = { connected: true, focuser: { connected: true, moving: false, position: 500 } };

describe("Intelligence automation claims", () => {
  it("keeps a possible or external sweep Unknown", () => {
    expect(engagedModes(connected, { phase: "unknown", reason: "Timed out" }).Focus).toEqual({
      label: "Unknown",
      detail: "Timed out",
    });
    expect(engagedModes(connected, { phase: "running" }).Focus.label).toBe("Unknown");
    expect(engagedModes(connected, { phase: "running", startedAt: 10 }).Focus.label).toBe("Unknown");
    const busy = { ...connected, busy: { autofocus: true } as EquipmentState["busy"] };
    expect(engagedModes(busy, { phase: "running", startedAt: 10 }).Focus.label).toBe("CLASSICAL AF");
  });

  it("requires fresh rig state for manual control and reports actual safety and guiding", () => {
    expect(engagedModes(undefined, { phase: "unknown" }).Exposure.label).toBe("Unknown");
    expect(engagedModes(connected, { phase: "ready" }).Focus.label).toBe("MANUAL");
    const engaged = engagedModes(
      {
        ...connected,
        safety: { state: "unsafe" },
        guiding: { connected: true, state: "guiding" },
      },
      { phase: "ready" },
    );
    expect(engaged["Cloud / safety"].label).toBe("SAFETY HOLD");
    expect(engaged.Guiding.label).toBe("PHD2");
  });

  it("shows advice and shadow evaluation only with evidence", () => {
    expect(focusAdvisory({ status: "uninitialized", refocus_recommended: true }).label).toBe("none active");
    expect(focusAdvisory({ status: "ok", refocus_recommended: true }).label).toBe("Refocus advised");
    const preview = mapSharedObservation(daemonObservation("AnalysisUnavailable", { fqe_hfr_px: 2.5 }));
    expect(shadowModels(undefined, preview).focus.label).toBe("—");
    const measured = mapSharedObservation(daemonObservation("Valid", { fqe_hfr_px: 2.5 }));
    expect(shadowModels(undefined, measured).focus.label).toBe("FQE");
  });
});
