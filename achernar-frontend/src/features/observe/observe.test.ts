// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { focusAnalysis, MEASUREMENTS_NEED_DIRECT } from "./focus/focusAnalysis";
import { focusJogSteps, isEditableTarget, pageKey, viewportKey } from "./keys";
import { INSPECTOR_SPECS, inspectorClass, LAYOUT_KEY, loadInspectorLayout, saveInspectorLayout, viewportTooNarrow } from "./layout/observeLayout";
import { resolvePanel, stepPanel } from "./inspectorPanels";
import { nextStretch } from "./observeStore";
import type { SharedObservation } from "@/lib/telemetry/visionObservation";

const key = (k: string, target: EventTarget | null = document.body, mods: Partial<{ ctrlKey: boolean; metaKey: boolean; altKey: boolean }> = {}) => ({
  key: k,
  ctrlKey: false,
  metaKey: false,
  altKey: false,
  target,
  ...mods,
});

describe("Observe keys (plan 5.7)", () => {
  it("maps the viewport keys", () => {
    expect(["f", "1", "+", "-", " ", "s", "x"].map((k) => viewportKey(key(k), true))).toEqual([
      "fit", "actual", "step-in", "step-out", "freeze", "stretch", "crosshair",
    ]);
    expect(["i", "[", "]"].map((k) => pageKey(key(k), true))).toEqual(["inspector", "previous-tab", "next-tab"]);
  });

  it("never fires in an editable element, with a modifier, or with character shortcuts off", () => {
    const input = document.createElement("input");
    const editable = document.createElement("div");
    editable.setAttribute("contenteditable", "true");
    const listbox = document.createElement("div");
    listbox.setAttribute("role", "listbox");
    const option = document.createElement("span");
    listbox.appendChild(option);
    expect(isEditableTarget(input)).toBe(true);
    expect(isEditableTarget(editable)).toBe(true);
    expect(isEditableTarget(option)).toBe(true);
    expect(viewportKey(key("f", input), true)).toBeNull();
    expect(pageKey(key("i", editable), true)).toBeNull();
    expect(viewportKey(key("f", document.body, { metaKey: true }), true)).toBeNull();
    expect(viewportKey(key("f"), false)).toBeNull();
    expect(pageKey(key("]"), false)).toBeNull();
  });

  it("uses 100-step focus jogs only when Shift is held", () => {
    expect(focusJogSteps(key("K"), true)).toBe(10);
    expect(focusJogSteps({ ...key("K"), shiftKey: true }, true)).toBe(100);
    expect(focusJogSteps({ ...key("j"), repeat: true }, true)).toBeNull();
  });

  it("S cycles Off → Boost → Manual → Off", () => {
    expect(nextStretch("off")).toBe("boost");
    expect(nextStretch("boost")).toBe("manual");
    expect(nextStretch("manual")).toBe("off");
  });
});

describe("Observe layout (plan 6.1.1)", () => {
  it("picks the inspector width by class; below 840 it is a Sheet", () => {
    expect(inspectorClass("large", true)).toBe("xl");
    expect(inspectorClass("large", false)).toBe("large");
    expect(inspectorClass("expanded", false)).toBe("expanded");
    expect(inspectorClass("medium", false)).toBe("sheet");
    expect(inspectorClass("compact", true)).toBe("sheet");
    expect([INSPECTOR_SPECS.xl.defaultPx, INSPECTOR_SPECS.large.defaultPx, INSPECTOR_SPECS.expanded.defaultPx]).toEqual([340, 320, 300]);
  });

  it("persists per class under the observe key, clamped, keeping other keys", () => {
    const map = new Map<string, string>([[LAYOUT_KEY, JSON.stringify({ shell: { sidebar: 224 } })]]);
    const store = { getItem: (k: string) => map.get(k) ?? null, setItem: (k: string, v: string) => void map.set(k, v) };
    expect(loadInspectorLayout("large", store)).toEqual({ sizePx: 320, collapsed: false });
    saveInspectorLayout("large", { sizePx: 999, collapsed: true }, store);
    saveInspectorLayout("expanded", { sizePx: 280, collapsed: false }, store);
    expect(loadInspectorLayout("large", store)).toEqual({ sizePx: 400, collapsed: true });
    expect(loadInspectorLayout("expanded", store)).toEqual({ sizePx: 280, collapsed: false });
    expect(JSON.parse(map.get(LAYOUT_KEY)!).shell).toEqual({ sidebar: 224 });
  });

  it("survives blocked or corrupt storage", () => {
    const throwing = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(loadInspectorLayout("xl", throwing)).toEqual({ sizePx: 340, collapsed: false });
    expect(() => saveInspectorLayout("xl", { sizePx: 300, collapsed: false }, throwing)).not.toThrow();
    const corrupt = { getItem: () => "{not json", setItem: () => undefined };
    expect(loadInspectorLayout("xl", corrupt)).toEqual({ sizePx: 340, collapsed: false });
  });

  it("collapses the inspector when the viewport would drop below 480 px", () => {
    expect(viewportTooNarrow(479)).toBe(true);
    expect(viewportTooNarrow(480)).toBe(false);
    expect(viewportTooNarrow(0)).toBe(false);
  });

  it("the ?panel parameter names a tab of the mode, else its default; [ and ] wrap", () => {
    expect(resolvePanel("live", "capture")).toBe("capture");
    expect(resolvePanel("live", "focus")).toBe("camera");
    expect(resolvePanel("live", "display")).toBe("display");
    expect(resolvePanel("focus", null)).toBe("focus");
    expect(stepPanel("live", "capture", 1)).toBe("display");
    expect(stepPanel("live", "quality", 1)).toBe("camera");
    expect(stepPanel("focus", "camera", -1)).toBe("focus");
  });
});

describe("focus assist chip (plan 6.1.9)", () => {
  const obs = (patch: Partial<SharedObservation>) => ({ status: "AnalysisUnavailable", analysisUnavailableReason: null, starCount: null, starCountUsed: null, ...patch }) as SharedObservation;

  it("relay only: Unsupported, measurements need a direct connection", () => {
    expect(focusAnalysis({ reachable: false, observation: null, last: null, ageMs: null }).chip).toEqual({
      level: "unsupported",
      label: MEASUREMENTS_NEED_DIRECT,
    });
  });

  it("preview format: Unknown 'Analysis unavailable' with the daemon's reason verbatim", () => {
    const o = obs({ analysisUnavailableReason: "preview stream format MJPEG is not analysable" });
    const result = focusAnalysis({ reachable: true, observation: o, last: o, ageMs: 400 });
    expect(result.chip).toEqual({ level: "unknown", label: "Analysis unavailable: preview stream format MJPEG is not analysable" });
    expect(result.measured).toBe(false);
  });

  it("no observation: Unknown 'Not analysed'; an old one is Stale", () => {
    expect(focusAnalysis({ reachable: true, observation: null, last: null, ageMs: null }).chip).toEqual({ level: "unknown", label: "Not analysed" });
    const o = obs({});
    expect(focusAnalysis({ reachable: true, observation: null, last: o, ageMs: 6000 }).chip).toMatchObject({ level: "stale", age: 6000 });
  });

  it("a measured stream is flagged for the M6 measured assist", () => {
    const o = obs({ status: "Valid", starCountUsed: 38 });
    expect(focusAnalysis({ reachable: true, observation: o, last: o, ageMs: 100 }).measured).toBe(true);
  });
});
