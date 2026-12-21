/*
 * A PaneBoundary for an Observe pane (plan 6.0 D22, scenario S15): the
 * viewer and the inspector fail on their own. The boundary's fallback names
 * what failed, says hardware state is unchanged and offers [Reload pane];
 * this wrapper adds the lab-only crash fixture note and the console record.
 */

import type { ErrorInfo, ReactNode } from "react";
import { PaneBoundary } from "@/components/instrument";
import { describeError } from "@/components/instrument/describeError";
import { cn } from "@/lib/utils";
import { recordPaneError } from "./history/activityModel";
import { noteFixtureCrash } from "./fixtureCrash";

export function ObservePaneBoundary({ name, children, className }: { name: string; children: ReactNode; className?: string }) {
  const onError = (error: unknown, info: ErrorInfo) => {
    noteFixtureCrash(error, name.toLowerCase());
    recordPaneError(name, describeError(error));
    console.error(`${name} failed to render`, error, info.componentStack);
  };
  return (
    <div data-slot="observe-pane" className={cn("relative flex min-h-0 min-w-0 flex-col", className)}>
      <PaneBoundary name={name} onError={onError}>
        {children}
      </PaneBoundary>
    </div>
  );
}
