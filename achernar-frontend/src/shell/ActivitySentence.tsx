/*
 * The activity sentence (plan 5.4 item 5): the daemon's status in one
 * truncating line, "Live view on · Canon EOS R50", "Exposing · est. 42 of
 * 120 s". "receiving 29.1 fps" is added only while a viewer subscribes to
 * the preview service. Without a fresh status it says so; it never repeats
 * the last known state as current.
 */

import { useShallow } from "zustand/react/shallow";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { usePreviewStats } from "@/lib/preview/stats";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { activitySentence, captureProgressLabel } from "./statusViews";

function useActivitySentence(): string | null {
  const { data, now } = useStatusStore(useShallow((s) => ({ data: s.data, now: s.now })));
  const captureProgress = useCommandStore((s) => captureProgressLabel(s.records, s.order));
  const preview = usePreviewStats(useShallow((s) => ({ subscribers: s.subscribers, fps: s.fps, lastFreshFrameAt: s.lastFreshFrameAt })));
  return activitySentence({ data, captureProgress, preview, now });
}

export function ActivitySentence({ className }: { className?: string }) {
  const sentence = useActivitySentence();
  return (
    <p
      data-slot="activity-sentence"
      className={cn("min-w-0 truncate text-base", sentence ? "text-fg" : "text-fg-tertiary", className)}
    >
      <span className="sr-only">Daemon activity: </span>
      {sentence ?? "No current status"}
    </p>
  );
}
