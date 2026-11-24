/*
 * The inspector tab as the `?panel=` search parameter (plan 5.2), replaced
 * rather than pushed, so tab changes do not fill the history.
 */

import { useCallback } from "react";
import { useSearchParams } from "react-router-dom";
import { resolvePanel, type InspectorPanel } from "./inspectorPanels";

export function useInspectorPanel(mode: "live" | "focus") {
  const [params, setParams] = useSearchParams();
  const panel = resolvePanel(mode, params.get("panel"));
  const setPanel = useCallback(
    (next: InspectorPanel) => {
      setParams(
        (prev) => {
          const updated = new URLSearchParams(prev);
          updated.set("panel", next);
          return updated;
        },
        { replace: true },
      );
    },
    [setParams],
  );
  return { panel, setPanel };
}
