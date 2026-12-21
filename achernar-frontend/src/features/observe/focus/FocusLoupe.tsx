import { useShallow } from "zustand/react/shallow";
import { formatNumber } from "@/lib/format";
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
        {analysis.measured && analysis.observation?.hfrPx != null && (
          <p className="font-mono text-xs">HFR {formatNumber(analysis.observation.hfrPx, { decimals: 2 })} px</p>
        )}
      </div>
      <p
        data-slot="focus-provenance"
        className="pointer-events-none bg-well-plate px-1.5 py-0.5 font-mono text-xs text-well-fg"
      >
        {focusProvenance(stats.encoding, stats.width, stats.height, analysis.measured)}
      </p>
    </>
  );
}

export function FocusLoupe() {
  return <ImageViewport mode="focus" hudExtra={<FocusLoupeHud />} />;
}
