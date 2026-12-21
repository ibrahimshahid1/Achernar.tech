import { lazy, Suspense } from "react";
import { useShallow } from "zustand/react/shallow";
import { Button } from "@/components/ui/button";
import { PanelHeader, StatusChip } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import { usePreviewStats } from "@/lib/preview/stats";
import { formatNumber, formatTimestamp } from "@/lib/format";
import { useFocusTrend } from "../history/sessionHistory";
import { spread } from "../inspector/qualityModel";
import { FocusFocuser } from "./FocusFocuser";
import { cn } from "@/lib/utils";
import { LOUPE_OPTIONS, useObserveStore } from "../observeStore";
import { focusProvenance } from "../viewer/provenance";
import { FOCUS_GUIDANCE } from "./focusAnalysis";
import { useFocusAnalysis } from "./useFocusAnalysis";

const FocusRunCard = lazy(() => import("./FocusRunCard"));
const FocusDrift = lazy(() => import("./FocusDrift"));

export function FocusTab() {
  const analysis = useFocusAnalysis();
  const stats = usePreviewStats(useShallow((s) => ({ encoding: s.encoding, width: s.width, height: s.height })));
  const { loupeZoom, pinned, viewer, setPinned } = useObserveStore(
    useShallow((s) => ({ loupeZoom: s.loupeZoom, pinned: s.pinned, viewer: s.viewer, setPinned: s.setPinned })),
  );
  const observation = analysis.observation;
  const { best, resetBest } = useFocusTrend();

  return (
    <div data-slot="focus-tab" className="flex flex-col">
      <PanelHeader title="Focus assist" headingLevel={3} />
      <div className="flex flex-col gap-2 p-2">
        <StatusChip {...analysis.chip} />
        <p className="font-mono text-xs text-fg-secondary">
          {focusProvenance(stats.encoding, stats.width, stats.height, analysis.measured)}
        </p>
        {analysis.measured ? (
          <div className="grid gap-1">
            <p className="font-mono text-readout-lg tabular-nums">
              {observation?.hfrPx != null ? formatNumber(observation.hfrPx, { decimals: 2 }) + " px" : "—"}{" "}
              <span className="text-sm text-fg-secondary">HFR</span>
            </p>
            <p className="text-sm text-fg-secondary">
              Star spread, 1σ · {spread(observation?.hfrPx, observation?.hfrLogSigma)}
            </p>
            <p className="text-sm text-fg-secondary">Stars used · {formatNumber(observation?.starCountUsed)}</p>
            <p className="text-sm text-fg-secondary">
              HFD · {observation?.hfdPx != null ? formatNumber(observation.hfdPx, { decimals: 2 }) + " px" : "—"}
            </p>
            <div className="mt-1 flex flex-wrap items-baseline gap-2 border-t border-border-subtle pt-1 text-sm">
              <p>
                Best this session ·{" "}
                {best ? formatNumber(best.hfr, { decimals: 2 }) + " px · " + formatTimestamp(best.atMs) : "—"}
              </p>
              <Button variant="ghost" size="sm" disabled={!best} onClick={resetBest}>
                Reset best
              </Button>
            </div>
          </div>
        ) : (
          <p className="text-sm text-fg">
            {observation?.status === "AnalysisUnavailable" ? FOCUS_GUIDANCE : "Focus by eye at 400% on a bright star."}
          </p>
        )}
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
          {pinned
            ? `Pinned point ${pinned.x}, ${pinned.y}: 200% and 400% centre on it.`
            : "Click or tap the frame to pin a point; 200% and 400% centre on it."}
        </p>
        {pinned ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => setPinned(null)}
            className={cn("self-start", FOCUS_RING)}
          >
            Clear pinned point
          </Button>
        ) : null}
      </div>
      <FocusFocuser />
      <Suspense fallback={<p className="p-2">Loading autofocus and drift…</p>}>
        <FocusRunCard />
        <FocusDrift />
      </Suspense>
    </div>
  );
}
