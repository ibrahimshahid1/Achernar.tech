/* The URL and [ / ] shortcuts share the tab order in inspectorPanels. */

import { lazy, Suspense } from "react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { FOCUS_RING } from "@/components/instrument/tones";
import { cn } from "@/lib/utils";
import { CameraTab } from "./inspector/CameraTab";
import { inspectorPanels, type InspectorPanel } from "./inspectorPanels";
import { useInspectorPanel } from "./useInspectorPanel";

// Equipment shares the camera session and command UI. Keep the archive
// rendering and capture form off the default live-view path.
const CaptureTab = lazy(() => import("./inspector/CaptureTab").then((m) => ({ default: m.CaptureTab })));

const MobileCameraPanel = lazy(() => import("./inspector/MobileObserveControls").then((m) => ({ default: m.MobileCameraPanel })));
const FocusTab = lazy(() => import("./focus/FocusTab").then((m) => ({ default: m.FocusTab })));
const DisplayTab = lazy(() => import("./inspector/DisplayTab"));
const QualityTab = lazy(() => import("./inspector/QualityTab"));

const LABELS: Record<InspectorPanel, string> = {
  camera: "Camera",
  capture: "Capture",
  display: "Display",
  quality: "Quality",
  focus: "Focus",
};

export function ObserveInspector({ mode, compact = false }: { mode: "live" | "focus"; compact?: boolean }) {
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
        className="h-auto w-full shrink-0 flex-wrap justify-start gap-1 border-b border-border px-1 pb-1"
      >
        {panels.map((id) => (
          <TabsTrigger key={id} value={id} className={cn("flex-auto px-1 text-xs", compact && "min-h-11", FOCUS_RING)}>
            {LABELS[id]}
          </TabsTrigger>
        ))}
      </TabsList>
      <TabsContent value="camera" className="min-h-0 flex-1 overflow-auto">
        {compact ? <Suspense fallback={<p className="p-3">Loading camera…</p>}><MobileCameraPanel /></Suspense> : <CameraTab />}
      </TabsContent>
      <TabsContent value="capture" className="min-h-0 flex-1 overflow-auto">
        <Suspense fallback={<p className="p-3">Loading capture controls…</p>}>
          <CaptureTab showCapture={!compact} />
        </Suspense>
      </TabsContent>
      <TabsContent value="display" className="min-h-0 flex-1 overflow-auto">
        <Suspense fallback={<p className="p-3">Loading display…</p>}>
          <DisplayTab />
        </Suspense>
      </TabsContent>
      <TabsContent value="quality" className="min-h-0 flex-1 overflow-auto">
        <Suspense fallback={<p className="p-3">Loading measurements…</p>}>
          <QualityTab />
        </Suspense>
      </TabsContent>
      {mode === "focus" ? (
        <TabsContent value="focus" className="min-h-0 flex-1 overflow-auto">
          <Suspense fallback={<p className="p-3">Loading focus controls…</p>}>
            <FocusTab />
          </Suspense>
        </TabsContent>
      ) : null}
    </Tabs>
  );
}
