/*
 * FocusLoupe (plan 6.1.9 "Visual assist", 7.2): the viewport in Focus mode.
 * Fit, 200% and 400% centre zoom with nearest-neighbour sampling (toolbar,
 * Focus tab), the pinned-point marker (click or tap the frame), and the
 * crosshair (X). On the image: the measurement chip ("Analysis unavailable"
 * with the daemon's reason verbatim on a preview format) and the provenance
 * "Preview JPEG 960×640 · display-referred · not measured". No HFR.
 */

import { useShallow } from "zustand/react/shallow";
import { StatusChip } from "@/components/instrument";
import { usePreviewStats } from "@/lib/preview/stats";
import { ImageViewport } from "../viewer/ImageViewport";
import { focusProvenance } from "../viewer/provenance";
import { useFocusAnalysis } from "./useFocusAnalysis";

/** The loupe's HUD lines. ObservePage passes them to the one ImageViewport, so switching modes keeps the renderer. */
export function FocusLoupeHud() {
  const analysis = useFocusAnalysis();
  const stats = usePreviewStats(useShallow((s) => ({ encoding: s.encoding, width: s.width, height: s.height })));
  return (
    <>
      <div data-slot="focus-analysis" className="pointer-events-none bg-well-plate px-1.5">
        <StatusChip {...analysis.chip} />
      </div>
      <p data-slot="focus-provenance" className="pointer-events-none bg-well-plate px-1.5 py-0.5 font-mono text-xs text-well-fg">
        {focusProvenance(stats.encoding, stats.width, stats.height)}
      </p>
    </>
  );
}

export function FocusLoupe() {
  return <ImageViewport mode="focus" hudExtra={<FocusLoupeHud />} />;
}
