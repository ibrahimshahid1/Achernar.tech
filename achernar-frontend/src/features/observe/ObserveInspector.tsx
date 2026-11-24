/*
 * The Observe inspector (plan 6.1.1, 6.1.4, 6.1.5, 6.1.9): Camera and Capture
 * tabs, plus Focus in Focus mode. The tab is the `?panel=camera|capture|focus`
 * search parameter (plan 5.2). Display and Quality arrive in M6 and are not
 * shown before then. `[` and `]` step through the tabs (ObservePage).
 */

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { FOCUS_RING } from "@/components/instrument/tones";
import { cn } from "@/lib/utils";
import { FocusTab } from "./focus/FocusTab";
import { CameraTab } from "./inspector/CameraTab";
import { CaptureTab } from "./inspector/CaptureTab";
import { inspectorPanels, type InspectorPanel } from "./inspectorPanels";
import { useInspectorPanel } from "./useInspectorPanel";

const LABELS: Record<InspectorPanel, string> = { camera: "Camera", capture: "Capture", focus: "Focus" };

export function ObserveInspector({ mode }: { mode: "live" | "focus" }) {
  const { panel, setPanel } = useInspectorPanel(mode);
  const panels = inspectorPanels(mode);
  return (
    <Tabs
      value={panel}
      onValueChange={(value) => setPanel(value as InspectorPanel)}
      className="flex h-full min-h-0 flex-col gap-0 bg-surface-1"
    >
      <TabsList
        variant="line"
        aria-label="Inspector"
        aria-keyshortcuts="[ ]"
        className="h-auto w-full shrink-0 justify-start gap-1 border-b border-border px-1 pb-1"
      >
        {panels.map((id) => (
          <TabsTrigger key={id} value={id} className={cn("flex-none px-2 text-micro uppercase", FOCUS_RING)}>
            {LABELS[id]}
          </TabsTrigger>
        ))}
      </TabsList>
      <TabsContent value="camera" className="min-h-0 flex-1 overflow-auto">
        <CameraTab />
      </TabsContent>
      <TabsContent value="capture" className="min-h-0 flex-1 overflow-auto">
        <CaptureTab />
      </TabsContent>
      {mode === "focus" ? (
        <TabsContent value="focus" className="min-h-0 flex-1 overflow-auto">
          <FocusTab />
        </TabsContent>
      ) : null}
    </Tabs>
  );
}
