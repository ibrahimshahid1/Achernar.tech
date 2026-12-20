/*
 * The inspector's tabs per mode and the `?panel=` rules (plan 5.2, 6.1.9).
 * Pure, so the keys and tests need no React.
 */

export type InspectorPanel = "camera" | "capture" | "display" | "quality" | "focus";

export function inspectorPanels(mode: "live" | "focus"): readonly InspectorPanel[] {
  return mode === "focus" ? ["camera", "capture", "display", "quality", "focus"] : ["camera", "capture", "display", "quality"];
}

/** The panel to show: the parameter when it names a tab of this mode, else the mode's default. */
export function resolvePanel(mode: "live" | "focus", requested: string | null): InspectorPanel {
  const panels = inspectorPanels(mode);
  if (requested && (panels as readonly string[]).includes(requested)) return requested as InspectorPanel;
  return mode === "focus" ? "focus" : "camera";
}

/** The neighbouring tab for `[` (−1) and `]` (+1), wrapping. */
export function stepPanel(mode: "live" | "focus", current: InspectorPanel, direction: 1 | -1): InspectorPanel {
  const panels = inspectorPanels(mode);
  const index = panels.indexOf(current);
  return panels[(index + direction + panels.length) % panels.length];
}
