/*
 * Observe (plan 6.1): Live (/observe) and Focus (/observe/focus).
 *
 * Layout per window class (plan 6.1.1):
 * - 840 px and wider: the viewport and a resizable inspector (300 / 320 /
 *   340 px by class, with its min and max), sizes and collapsed state kept
 *   per class in localStorage["achernar.layout.v1"]. `I` collapses it; it
 *   collapses on its own when the viewport would drop below 480 px wide.
 * - Below 840 px: the inspector is a right Sheet.
 * - Immersive is a CSS layout state the shell renders (header, navigation
 *   and status bar hidden, Stop floating). Here the inspector hides and the
 *   toolbar auto-hides after 3 s. The compact-height class enters it on its
 *   own. Fullscreen is only ever requested on document.documentElement.
 *
 * The viewer and the inspector each have their own error boundary (D22).
 */

import { useQueryClient } from "@tanstack/react-query";
import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type KeyboardEvent } from "react";
import { usePanelRef, type PanelSize } from "react-resizable-panels";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { useShellStore } from "@/lib/layout/shellStore";
import { useWindowClass } from "@/lib/layout/useWindowClass";
import { usePrefs } from "@/lib/theme/prefs";
import { acquireStatusPump } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { FocusLoupeHud } from "./focus/FocusLoupe";
import { useFocusJog } from "./focus/useFocusJog";
import { PAGE_KEYSHORTCUTS, focusJogSteps, pageKey } from "./keys";
import {
  INSPECTOR_SPECS,
  inspectorClass,
  loadInspectorLayout,
  saveInspectorLayout,
  SHEET_MAX_PX,
  viewportTooNarrow,
  type InspectorClass,
} from "./layout/observeLayout";
import { DesktopHistoryLayout, MobileHistory } from "./history/ObserveHistoryLayout";
import { stepPanel } from "./inspectorPanels";
import { ObserveInspector } from "./ObserveInspector";
import { useInspectorPanel } from "./useInspectorPanel";
import { ObservePaneBoundary } from "./ObservePaneBoundary";
import { ObserveToolbar } from "./ObserveToolbar";
import { useObserveStore } from "./observeStore";
import { ImageViewport } from "./viewer/ImageViewport";

const MobileObserveActions = lazy(() => import("./inspector/MobileObserveControls"));

export interface ObservePageProps {
  mode: "live" | "focus";
}

/** Controls in immersive mode hide after this long without input (plan 6.1.2). */
const AUTO_HIDE_MS = 3000;

const XL_QUERY = "(width >= 1600px)";

function subscribeXl(onChange: () => void): () => void {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return () => {};
  const list = window.matchMedia(XL_QUERY);
  list.addEventListener("change", onChange);
  return () => list.removeEventListener("change", onChange);
}

function readXl(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia(XL_QUERY).matches;
}

/** The extra-large class (1600 px and up) only changes pane widths (plan 5.3). */
function useExtraLarge(): boolean {
  return useSyncExternalStore(subscribeXl, readXl, () => false);
}

function fullscreenAvailable(): boolean {
  return typeof document !== "undefined" && document.fullscreenEnabled === true
    && typeof document.documentElement.requestFullscreen === "function";
}

/** Immersive controls: shown on input, hidden after 3 s idle. Always shown outside immersive. */
function useAutoHide(active: boolean) {
  const [visible, setVisible] = useState(true);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const poke = useCallback(() => {
    setVisible(true);
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = active ? setTimeout(() => setVisible(false), AUTO_HIDE_MS) : null;
  }, [active]);
  useEffect(() => {
    if (!active) return;
    timer.current = setTimeout(() => setVisible(false), AUTO_HIDE_MS);
    return () => {
      if (timer.current !== null) clearTimeout(timer.current);
      timer.current = null;
    };
  }, [active]);
  return { visible: !active || visible, poke };
}

export default function ObservePage({ mode }: ObservePageProps) {
  const jogFocus = useFocusJog();
  const client = useQueryClient();
  useEffect(() => acquireStatusPump(client), [client]);

  const windowClass = useWindowClass();
  const extraLarge = useExtraLarge();
  const cls: InspectorClass = inspectorClass(windowClass.width, extraLarge);
  const phone = windowClass.width === "compact" && !windowClass.compactHeight;
  const sheet = cls === "sheet";
  const characterShortcuts = usePrefs((p) => p.characterShortcuts);

  const [manualImmersive, setManualImmersive] = useState(false);
  const immersive = windowClass.compactHeight || manualImmersive;
  const inline = phone && !immersive;
  const setImmersive = useShellStore((s) => s.setImmersive);
  const inspectorOpen = useObserveStore((s) => s.inspectorOpen);
  const setInspectorOpen = useObserveStore((s) => s.setInspectorOpen);
  const { panel, setPanel } = useInspectorPanel(mode);
  const autoHide = useAutoHide(immersive);
  const requestedFullscreen = useRef(false);
  useEffect(() => {
    if (immersive) setInspectorOpen(false);
  }, [immersive, setInspectorOpen]);

  // ── Immersive ─────────────────────────────────────────────────────────
  // Publish the derived layout before paint. Rotating back ends automatic
  // immersive mode while preserving an explicit fullscreen choice.
  useLayoutEffect(() => {
    setImmersive(immersive);
    return () => setImmersive(false);
  }, [immersive, setImmersive]);

  const leaveFullscreen = useCallback(() => {
    if (requestedFullscreen.current && document.fullscreenElement === document.documentElement) {
      void document.exitFullscreen().catch(() => undefined);
    }
    requestedFullscreen.current = false;
  }, []);

  const toggleImmersive = useCallback(() => {
    if (immersive) {
      leaveFullscreen();
      setManualImmersive(false);
      return;
    }
    setManualImmersive(true);
    if (fullscreenAvailable() && !document.fullscreenElement) {
      requestedFullscreen.current = true;
      // Only <html>: the Night guard, dimmer, banners and Stop stay above the page (plan 3.4).
      void document.documentElement.requestFullscreen().catch(() => {
        requestedFullscreen.current = false;
      });
    }
  }, [immersive, leaveFullscreen]);

  useEffect(() => {
    if (typeof document === "undefined") return;
    const onChange = () => {
      // The browser's own exit (Esc) also leaves immersive, unless the window is compact-height.
      if (requestedFullscreen.current && !document.fullscreenElement) {
        requestedFullscreen.current = false;
        setManualImmersive(false);
      }
    };
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  useEffect(() => () => leaveFullscreen(), [leaveFullscreen]);

  // ── Inspector layout per class ────────────────────────────────────────
  const [layout, setLayout] = useState(() => (sheet ? null : loadInspectorLayout(cls as Exclude<InspectorClass, "sheet">)));
  const [layoutClass, setLayoutClass] = useState<InspectorClass>(cls);
  if (layoutClass !== cls) {
    // A class change: read that class's stored layout (render-time state update, no effect round trip).
    setLayoutClass(cls);
    setLayout(cls === "sheet" ? null : loadInspectorLayout(cls));
  }
  useEffect(() => {
    setInspectorOpen(cls === "sheet" ? false : !loadInspectorLayout(cls).collapsed);
  }, [cls, setInspectorOpen]);

  const inspectorRef = usePanelRef();
  const expanded = !sheet && inspectorOpen && !immersive;
  const wantExpanded = useRef(expanded);
  const lastSize = useRef<number | null>(layout?.sizePx ?? null);

  useEffect(() => {
    wantExpanded.current = expanded;
    const handle = inspectorRef.current;
    if (!handle) return;
    if (expanded && handle.isCollapsed()) handle.expand();
    if (!expanded && !handle.isCollapsed()) handle.collapse();
  }, [expanded, inspectorRef]);

  const persist = useCallback(
    (collapsed: boolean) => {
      if (cls === "sheet") return;
      saveInspectorLayout(cls, { sizePx: lastSize.current ?? INSPECTOR_SPECS[cls].defaultPx, collapsed });
    },
    [cls],
  );

  const onInspectorResize = (size: PanelSize) => {
    if (size.inPixels > 0) lastSize.current = size.inPixels;
    if (immersive) return;
    // A drag past the minimum collapses it; a drag out of the collapsed state opens it.
    if (size.inPixels === 0 && wantExpanded.current) setInspectorOpen(false);
    if (size.inPixels > 0 && !wantExpanded.current) setInspectorOpen(true);
  };

  const onViewerResize = (size: PanelSize) => {
    if (wantExpanded.current && viewportTooNarrow(size.inPixels)) setInspectorOpen(false);
  };

  const toggleInspector = useCallback(() => {
    const next = !useObserveStore.getState().inspectorOpen;
    setInspectorOpen(next);
    if (!sheet) persist(!next);
  }, [persist, setInspectorOpen, sheet]);

  // ── Page keys: I, [ and ] (plan 5.7) ─────────────────────────────────
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    autoHide.poke();
    if (event.key === "Escape" && immersive && !windowClass.compactHeight && !event.defaultPrevented) {
      leaveFullscreen();
      setManualImmersive(false);
      return;
    }
    const jog = mode === "focus" && !event.defaultPrevented ? focusJogSteps(event, characterShortcuts) : null;
    if (jog !== null) {
      event.preventDefault();
      jogFocus(jog);
      return;
    }
    const key = pageKey(event, characterShortcuts);
    if (!key) return;
    event.preventDefault();
    if (key === "inspector") {
      if (!inline) toggleInspector();
    }
    else setPanel(stepPanel(mode, panel, key === "next-tab" ? 1 : -1));
  };

  const viewer = (
    <ObservePaneBoundary name="Viewer" className="h-full">
      <ImageViewport mode={mode} hudExtra={mode === "focus" ? <FocusLoupeHud /> : undefined} />
    </ObservePaneBoundary>
  );

  const inspector = (
    <ObservePaneBoundary name="Inspector" className="h-full">
      <ObserveInspector mode={mode} compact={inline} />
    </ObservePaneBoundary>
  );

  const toolbar = (
    <div
      data-slot="observe-toolbar"
      className={cn(
        "shrink-0 border-b border-border",
        immersive && "absolute inset-x-0 top-0 z-10 pe-16 ps-14",
        !autoHide.visible && "invisible",
      )}
    >
      <ObserveToolbar
        mode={mode}
        inspectorOpen={sheet || immersive ? inspectorOpen : expanded}
        onToggleInspector={inline ? undefined : toggleInspector}
        onToggleImmersive={toggleImmersive}
      />
    </div>
  );

  const spec = sheet ? null : INSPECTOR_SPECS[cls];

  return (
    <div
      data-slot="observe-page"
      data-mode={mode}
      data-immersive={immersive || undefined}
      aria-keyshortcuts={mode === "focus" ? PAGE_KEYSHORTCUTS + " J K Shift+J Shift+K" : PAGE_KEYSHORTCUTS}
      onKeyDown={onKeyDown}
      onPointerMove={autoHide.poke}
      onPointerDown={autoHide.poke}
      className="relative flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden bg-surface-1"
    >
      <h1 className="sr-only">{mode === "focus" ? "Observe · Focus" : "Observe · Live"}</h1>
      {toolbar}
      <div className={cn("flex min-h-0 flex-1", inline && "flex-col overflow-y-auto")} data-slot={inline ? "observe-phone" : undefined}>
        {inline ? (
          <>
            <div className="flex aspect-[3/2] max-h-[55dvh] min-w-0 shrink-0 flex-col">{viewer}</div>
            <aside aria-label="Inspector" className="min-w-0 border-t border-border">{inspector}</aside>
            <MobileHistory mode={mode} inline />
          </>
        ) : immersive || sheet || !spec || !layout ? (
          <>
            <div className="flex min-h-0 min-w-0 flex-1 flex-col">
              {viewer}
              {!immersive && <MobileHistory mode={mode} inline={false} />}
            </div>
            <Sheet open={(sheet || immersive) && inspectorOpen} onOpenChange={setInspectorOpen}>
              <SheetContent side="right" className="w-full gap-0 p-0" style={{ maxWidth: SHEET_MAX_PX }}>
                <SheetHeader className="sr-only">
                  <SheetTitle>Inspector</SheetTitle>
                  <SheetDescription>Camera, capture and focus controls for Observe.</SheetDescription>
                </SheetHeader>
                <aside aria-label="Inspector" className="flex min-h-0 flex-1 flex-col pt-10">
                  {inspector}
                </aside>
              </SheetContent>
            </Sheet>
          </>
        ) : (
          <ResizablePanelGroup
            key={cls}
            id={`observe-${cls}`}
            orientation="horizontal"
            onLayoutChanged={(_layout, meta) => {
              if (meta.isUserInteraction) persist(!wantExpanded.current);
            }}
          >
            <ResizablePanel id="viewer" onResize={onViewerResize} className="flex min-h-0 min-w-0 flex-col">
              <DesktopHistoryLayout mode={mode} cls={cls}>{viewer}</DesktopHistoryLayout>
            </ResizablePanel>
            <ResizableHandle aria-label="Resize inspector" className={cn(immersive && "hidden")} />
            <ResizablePanel
              id="inspector"
              panelRef={inspectorRef}
              defaultSize={layout.collapsed ? 0 : layout.sizePx}
              minSize={spec.minPx}
              maxSize={spec.maxPx}
              collapsible
              collapsedSize={0}
              onResize={onInspectorResize}
              className="flex min-h-0 flex-col"
            >
              <aside aria-label="Inspector" className="flex h-full min-h-0 flex-col border-l border-border">
                {inspector}
              </aside>
            </ResizablePanel>
          </ResizablePanelGroup>
        )}
      </div>
      {inline && (
        <Suspense fallback={null}>
          <MobileObserveActions />
        </Suspense>
      )}
    </div>
  );
}
