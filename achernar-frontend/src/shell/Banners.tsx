/*
 * The banner slot at the top of the workspace column, outside every
 * workspace boundary (plan 4.7, 4.8, D22): one-line notices ("Press again to
 * leave Night", the first-Night calibration line), the latched Stop banner,
 * then one alert banner. Nothing here takes focus.
 */

import { useStatusStore } from "@/lib/telemetry/statusStore";
import { lazy, Suspense, useEffect } from "react";
import { StatusChip } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { usePrefs } from "@/lib/theme/prefs";
import { AlertBanner } from "./AlertBanner";
import { useNotices } from "./shellUi";
import { StoppedBanner } from "./StoppedBanner";
const DimmerSlider = lazy(() => import("./ThemeControls").then((m) => ({ default: m.DimmerSlider })));

export const NIGHT_CALIBRATION = "Set screen brightness to minimum, then adjust the dimmer until text is just readable.";

function Notice() {
  const notice = useNotices((s) => s.notice);
  // A notice lasts until its time; then it removes itself.
  useEffect(() => {
    if (!notice) return;
    const dismiss = () => useNotices.getState().dismiss(notice.id);
    const ms = notice.until - Date.now();
    if (ms <= 0) {
      dismiss();
      return;
    }
    const timer = setTimeout(dismiss, ms);
    return () => clearTimeout(timer);
  }, [notice]);
  if (!notice) return null;
  return (
    <div data-slot="shell-notice" data-notice={notice.id} className="flex items-center border-b border-border px-3 py-1">
      <StatusChip level="standby" label={notice.text} size="md" />
    </div>
  );
}

/** First Night use (plan 3.4): one line, the dimmer, and Done. */
function NightCalibration() {
  const show = usePrefs((s) => s.theme === "night" && !s.nightCalibrated);
  if (!show) return null;
  return (
    <div data-slot="night-calibration" className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-border px-3 py-1.5">
      <p className="min-w-0 flex-1 text-base text-fg">{NIGHT_CALIBRATION}</p>
      <Suspense fallback={null}>
        <DimmerSlider className="w-72 max-w-full" showReset={false} />
      </Suspense>
      <Button type="button" variant="outline" size="sm" onClick={() => usePrefs.getState().set({ nightCalibrated: true })}>
        Done
      </Button>
    </div>
  );
}

const ResumeBlocks = lazy(() => import("@/features/equipment/ResumeBlocks"));

export function Banners() {
  const blocked = useStatusStore((s) => Boolean(s.data?.resume_blocks?.length));
  return (
    <div data-slot="banner-slot" className="flex shrink-0 flex-col">
      <NightCalibration />
      <Notice />
      <StoppedBanner />
      {blocked && <Suspense fallback={<p role="alert">Automatic captures blocked</p>}><ResumeBlocks /></Suspense>}
      <AlertBanner />
    </div>
  );
}
