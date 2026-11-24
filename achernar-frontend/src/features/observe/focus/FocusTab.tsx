/*
 * The inspector's Focus tab (plan 6.1.9), M4 scope: the visual assist only.
 * The measurement chip, provenance, guidance and the loupe zooms; the
 * focuser section says "No focuser connected" when there is none. Focuser
 * controls, the autofocus run card and drift arrive in M6+, so a connected
 * focuser gets a PlannedNotice, never a fake control.
 */

import { useShallow } from "zustand/react/shallow";
import { Button } from "@/components/ui/button";
import { PanelHeader, PlannedNotice, StatusChip } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import { usePreviewStats } from "@/lib/preview/stats";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { LOUPE_OPTIONS, useObserveStore } from "../observeStore";
import { focusProvenance } from "../viewer/provenance";
import { FOCUS_GUIDANCE } from "./focusAnalysis";
import { useFocusAnalysis } from "./useFocusAnalysis";

export function FocusTab() {
  const analysis = useFocusAnalysis();
  const stats = usePreviewStats(useShallow((s) => ({ encoding: s.encoding, width: s.width, height: s.height })));
  const { loupeZoom, pinned, viewer, setPinned } = useObserveStore(
    useShallow((s) => ({ loupeZoom: s.loupeZoom, pinned: s.pinned, viewer: s.viewer, setPinned: s.setPinned })),
  );
  const status = useStatusStore((s) => s.data);
  const focuser = status?.focuser;

  return (
    <div data-slot="focus-tab" className="flex flex-col">
      <PanelHeader title="Focus assist" headingLevel={3} />
      <div className="flex flex-col gap-2 p-2">
        <StatusChip {...analysis.chip} />
        <p className="font-mono text-xs text-fg-secondary">{focusProvenance(stats.encoding, stats.width, stats.height)}</p>
        <p className="text-sm text-fg">{FOCUS_GUIDANCE}</p>
        {analysis.measured ? (
          <PlannedNotice feature="Measured focus assist (HFR, best this session, trend)" requires="the M6 Focus mode" />
        ) : null}
      </div>
      <PanelHeader title="Loupe" headingLevel={3} />
      <div className="flex flex-col gap-2 p-2">
        <div role="group" aria-label="Loupe zoom" className="flex flex-wrap gap-1">
          {LOUPE_OPTIONS.map((option) => (
            <Button
              key={option.label}
              type="button"
              variant="outline"
              size="sm"
              aria-pressed={loupeZoom === option.zoom}
              disabled={!viewer}
              onClick={() => viewer?.loupe(option.zoom)}
              className={cn("aria-pressed:bg-selection", FOCUS_RING)}
            >
              {option.label}
            </Button>
          ))}
        </div>
        <p className="text-sm text-fg-secondary">
          {pinned ? `Pinned point ${pinned.x}, ${pinned.y}: 200% and 400% centre on it.` : "Click or tap the frame to pin a point; 200% and 400% centre on it."}
        </p>
        {pinned ? (
          <Button type="button" variant="ghost" size="sm" onClick={() => setPinned(null)} className={cn("self-start", FOCUS_RING)}>
            Clear pinned point
          </Button>
        ) : null}
      </div>
      <PanelHeader title="Focuser" headingLevel={3} />
      <div className="flex flex-col gap-2 p-2">
        {!status ? (
          <StatusChip level="unknown" label="Focuser state unknown" />
        ) : focuser?.connected === true ? (
          <>
            <StatusChip level="standby" label={focuser.name ? `${focuser.name} connected` : "Focuser connected"} />
            <PlannedNotice feature="Focuser controls, autofocus and drift in Focus mode" requires="the M6 Focus mode" />
          </>
        ) : (
          <StatusChip level="off" label="No focuser connected" />
        )}
      </div>
    </div>
  );
}
