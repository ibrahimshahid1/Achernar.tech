/*
 * /legacy (plan 5.2, 8.4): the pre-redesign HardwareConsole, unchanged,
 * inside the shell's content area, in its own scrolling pane and the
 * `.legacy-root` + `.app-root` scope (the TopNav header is gone). M4 to M7.
 *
 * In Night it shows a notice instead (plan 8.4 rule 6): its hard-coded
 * blues and greens become unreadable dark reds under the guard.
 */

import { lazy } from "react";
import { Link } from "react-router-dom";
import { Pane } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { usePrefs } from "@/lib/theme/prefs";
import { leaveNightNow } from "./shellUi";
import { PageScroll } from "./WorkspacePanes";

const HardwareConsole = lazy(() => import("@/components/HardwareConsole"));

export const LEGACY_NIGHT_NOTICE = "The legacy console does not support Night. Use Observe, or leave Night to open it.";

export function LegacyRoute() {
  const night = usePrefs((s) => s.theme === "night");
  if (night) {
    return (
      <PageScroll>
        <Pane title="Legacy console" data-page="legacy-night-notice">
          <div className="flex max-w-prose flex-col gap-3 p-4">
            <p className="text-base text-fg">{LEGACY_NIGHT_NOTICE}</p>
            <div className="flex flex-wrap gap-2">
              <Button type="button" variant="outline" onClick={leaveNightNow}>Leave Night</Button>
              <Button asChild variant="outline">
                <Link to="/observe">Open Observe</Link>
              </Button>
            </div>
          </div>
        </Pane>
      </PageScroll>
    );
  }
  return (
    <div data-slot="legacy-pane" className="h-full overflow-y-auto">
      <div className="legacy-root">
        <div className="app-root">
          <HardwareConsole />
        </div>
      </div>
    </div>
  );
}
