import { lazy, Suspense, useEffect, useId, useState, type ReactNode } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import { LAYOUT_KEY, MIN_VIEWPORT, type InspectorClass } from "../layout/observeLayout";
import { ObserveSplit } from "../layout/ObserveSplit";
import { ObservePaneBoundary } from "../ObservePaneBoundary";
import { useTrendState } from "./sessionHistory";

const Trends = lazy(() => import("./Trends"));
const Timeline = lazy(() => import("./Timeline"));
const Activity = lazy(() => import("./Activity"));
const TabletHistory = lazy(() => import("./TabletHistory"));
const PANELS = ["Timeline", "Trends", "Activity"] as const;
export type HistoryPanel = (typeof PANELS)[number];
type DesktopClass = Exclude<InspectorClass, "sheet">;

const sizes: Record<DesktopClass, { initial: number; max: number }> = {
  expanded: { initial: 200, max: 360 },
  large: { initial: 200, max: 360 },
  xl: { initial: 220, max: 400 },
};

export interface HistoryView {
  panel: HistoryPanel;
  open: boolean;
  setOpen: (open: boolean) => void;
  choose: (panel: HistoryPanel) => void;
}

function useHistoryView(mode: "live" | "focus", initial: boolean): HistoryView {
  const measuring = useTrendState((state) => state.measuring);
  const autoTrend = mode === "focus" && measuring;
  const [panel, setPanel] = useState<HistoryPanel>(autoTrend ? "Trends" : "Timeline");
  const [open, setOpen] = useState(initial || autoTrend);
  const [autoHandled, setAutoHandled] = useState(autoTrend);
  const [trackedMode, setTrackedMode] = useState(mode);
  // Rediscover measured mode on entry, while respecting an operator's later
  // choice of another tab or a collapsed panel for the current mode.
  if (trackedMode !== mode) {
    setTrackedMode(mode);
    setAutoHandled(false);
  } else if (autoTrend && !autoHandled) {
    setAutoHandled(true);
    setPanel("Trends");
    setOpen(true);
  }
  const choose = (next: HistoryPanel) => {
    setPanel(next);
    setOpen(true);
  };
  return { panel, open, setOpen, choose };
}

function HistoryContents({ panel }: { panel: HistoryPanel }) {
  return (
    <div className="h-full min-h-0 overflow-y-auto">
      <p className="border-b border-border-subtle px-2 py-1 text-xs text-fg-secondary">
        Since this page loaded · up to 1 hour of measurements
      </p>
      <ObservePaneBoundary name={panel}>
        {panel === "Activity" ? <Activity /> : panel === "Timeline" ? <Timeline /> : <Trends />}
      </ObservePaneBoundary>
    </div>
  );
}

function HistoryTabs({ view }: { view: HistoryView }) {
  const panelId = useId();
  const Icon = view.open ? ChevronDown : ChevronUp;
  return (
    <Tabs
      value={view.panel}
      onValueChange={(value) => view.choose(value as HistoryPanel)}
      className="h-full min-h-0 gap-0"
      data-slot="observe-history"
    >
      <div className="flex min-h-8 shrink-0 items-center gap-1 border-b border-border">
        <TabsList variant="line" aria-label="Observe history" className="h-full min-w-0 shrink-0 gap-0 px-1">
          {PANELS.map((panel) => (
            <TabsTrigger
              value={panel}
              key={panel}
              onClick={() => view.choose(panel)}
              className="flex-none px-2 text-sm"
            >
              {panel}
            </TabsTrigger>
          ))}
        </TabsList>
        <Button
          variant="ghost"
          size="sm"
          aria-label={view.open ? "Collapse history" : "Expand history"}
          aria-expanded={view.open}
          aria-controls={panelId}
          className="ms-auto"
          onClick={() => view.setOpen(!view.open)}
        >
          <Icon />
        </Button>
      </div>
      <div id={panelId} className="min-h-0 flex-1 overflow-hidden" hidden={!view.open}>
        {view.open && (
          <TabsContent value={view.panel} className="h-full min-h-0">
            <HistoryContents panel={view.panel} />
          </TabsContent>
        )}
      </div>
    </Tabs>
  );
}

const STRIP = 34;

interface HistoryLayout {
  expanded: boolean;
  size: number;
}

function loadLayout(cls: DesktopClass): HistoryLayout {
  const fallback = { expanded: cls !== "expanded", size: sizes[cls].initial };
  try {
    const value: unknown = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "{}")?.observeHistory?.[cls];
    if (!value || typeof value !== "object" || !("size" in value) || !("expanded" in value)) return fallback;
    const size =
      typeof value.size === "number" && Number.isFinite(value.size)
        ? Math.max(120, Math.min(sizes[cls].max, value.size))
        : fallback.size;
    const expanded = typeof value.expanded === "boolean" ? value.expanded : fallback.expanded;
    return { expanded, size };
  } catch {
    return fallback;
  }
}

function saveLayout(cls: DesktopClass, settings: HistoryLayout) {
  try {
    const current = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "{}");
    const layout = current && typeof current === "object" && !Array.isArray(current) ? current : {};
    localStorage.setItem(
      LAYOUT_KEY,
      JSON.stringify({
        ...layout,
        observeHistory: { ...layout.observeHistory, [cls]: settings },
      }),
    );
  } catch {
    // The layout is kept in memory when storage is unavailable.
  }
}

export function DesktopHistoryLayout({
  cls,
  mode,
  children,
}: {
  cls: DesktopClass;
  mode: "live" | "focus";
  children: ReactNode;
}) {
  const [saved] = useState(() => loadLayout(cls));
  const [size, setSize] = useState(saved.size);
  const view = useHistoryView(mode, saved.expanded);
  const resize = (next: number, open: boolean) => {
    setSize(next);
    view.setOpen(open);
  };
  useEffect(() => {
    saveLayout(cls, { expanded: view.open, size });
  }, [cls, view.open, size]);

  return (
    <ObserveSplit
      axis="height"
      label="Resize history"
      frameMin={MIN_VIEWPORT.height}
      min={120}
      max={sizes[cls].max}
      collapsed={STRIP}
      size={size}
      open={view.open}
      onChange={resize}
      commit={resize}
      secondary={(expanded) => <HistoryTabs view={{ ...view, open: expanded }} />}
    >
      {children}
    </ObserveSplit>
  );
}

export function MobileHistory({ mode, inline }: { mode: "live" | "focus"; inline: boolean }) {
  const view = useHistoryView(mode, false);
  if (inline)
    return (
      <div className={cn("border-t border-border", view.open && "h-80 shrink-0")}>
        <HistoryTabs view={view} />
      </div>
    );
  return (
    <Suspense fallback={null}>
      <TabletHistory panels={PANELS} view={view}>
        <HistoryContents panel={view.panel} />
      </TabletHistory>
    </Suspense>
  );
}
