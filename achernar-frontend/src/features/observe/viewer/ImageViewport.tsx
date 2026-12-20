/*
 * ImageViewport (plan 6.1.2, 6.1.12, 7.2): the well, the renderer canvas,
 * gestures, keys, the HUD, overlays and the state message.
 *
 * - The well keeps a dark theme: data-theme is the page theme, except
 *   Daylight becomes Graphite (plan 3.13).
 * - WebGL2 canvas: data-night="shader" (the shader outputs (L, 0, 0) in
 *   Night). Canvas2D canvas: no data-night, so #night-luma filters it.
 * - Frames go straight from the preview service to the engine; React only
 *   sees the 4 Hz HUD and the 1 s status clock.
 * - Fit is sticky; wheel zooms about the cursor; drag pans; two pointers
 *   pinch; double-click or double-tap toggles Fit ↔ 100%.
 */

import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { useShallow } from "zustand/react/shallow";
import { mapSimulator } from "@/lib/status/mapCamera";
import { createRenderer } from "@/lib/preview/createRenderer";
import { OBSERVE_RATE_HZ, usePreviewServiceStore } from "@/lib/preview/previewService";
import type { RendererKind } from "@/lib/preview/renderer";
import { createFrameSampler } from "@/lib/preview/sampler";
import { usePreviewStream } from "@/lib/preview/usePreviewStream";
import { wheelFactor } from "@/lib/preview/view";
import { usePrefs, useResolvedTheme } from "@/lib/theme/prefs";
import { useThemeTokens } from "@/lib/theme/useThemeTokens";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { cn } from "@/lib/utils";
import { FixtureCrash, fixtureCrashArmed } from "../fixtureCrash";
import { VIEWPORT_KEYSHORTCUTS, viewportKey } from "../keys";
import { nextStretch, useObserveStore } from "../observeStore";
import { useObserveCamera, useViewportState } from "../useObserveCamera";
import { ViewerEngine } from "./engine";
import { useViewerHud } from "./hudStore";
import { liveStretchOf } from "./provenance";
import { savePreview } from "./savePreview";
import { ViewportHud } from "./ViewportHud";
import { ViewportMessage } from "./ViewportMessage";
import { ViewportOverlays } from "./ViewportOverlays";

export interface ImageViewportProps {
  mode: "live" | "focus";
  /** Focus mode's chip and provenance, under the live provenance line. */
  hudExtra?: ReactNode;
}

/** S15: a test-only crash (scenario 9.2), honoured only in lab builds. */
function CrashProbe() {
  if (fixtureCrashArmed("viewer")) throw new FixtureCrash("viewer");
  return null;
}

/** Device pixels per CSS pixel, capped on phones (plan 6.1.2 HiDPI). */
function backingDpr(): number {
  if (typeof window === "undefined") return 1;
  const dpr = window.devicePixelRatio || 1;
  const coarse = typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches;
  return Math.min(dpr, coarse ? 2 : 3);
}

const DOUBLE_TAP_MS = 300;
const DOUBLE_TAP_PX = 24;
const DRAG_THRESHOLD_PX = 3;

interface DragState {
  lastX: number;
  lastY: number;
  moved: number;
}

interface PinchState {
  distance: number;
  midX: number;
  midY: number;
}

export function ImageViewport({ mode, hudExtra }: ImageViewportProps) {
  const wellRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayImageRef = useRef<SVGGElement>(null);
  const overlayPinRef = useRef<SVGGElement>(null);
  const [engine] = useState(
    () => new ViewerEngine({ publishHud: (hud) => useViewerHud.setState(hud), sampler: createFrameSampler() }),
  );
  const [rendererKind, setRendererKind] = useState<RendererKind>("webgl2");
  const [canvasKey, setCanvasKey] = useState(0);

  const theme = useResolvedTheme();
  const wellTheme = theme === "daylight" ? "graphite" : theme;
  const themeState = useThemeTokens(wellRef);
  const characterShortcuts = usePrefs((p) => p.characterShortcuts);

  const camera = useObserveCamera();
  const ui = useObserveStore(
    useShallow((s) => ({
      stretch: s.stretch,
      params: s.stretch === "manual" ? s.manual : s.locked,
      radius: s.radius,
      crosshair: s.crosshair,
      grid: s.grid,
      frozenAt: s.frozenAt,
      pinned: s.pinned,
    })),
  );
  const frozen = ui.frozenAt !== null;
  const { state, banners, now } = useViewportState(camera, frozen);
  const image = useViewerHud(useShallow((s) => ({ width: s.imageWidth, height: s.imageHeight, renderer: s.renderer })));
  const status = useStatusStore((s) => s.data);
  const simulated = mapSimulator(camera.session.descriptor?.driver_id ?? status?.camera?.driver_id) !== null;
  const liveStretch = liveStretchOf(camera.session.descriptor?.controls);

  // ── Frames ────────────────────────────────────────────────────────────
  usePreviewStream(OBSERVE_RATE_HZ, {
    onFrame: (frame) => engine.onFrame(frame),
    onClear: () => engine.onClear(),
  });

  // ── Renderer ──────────────────────────────────────────────────────────
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const lost = () => {
      setRendererKind("canvas2d");
      setCanvasKey((key) => key + 1);
    };
    const result = createRenderer(canvas, rendererKind, { onContextLost: lost });
    if (!result.renderer) {
      if (result.retryWith && result.retryWith !== rendererKind) {
        setRendererKind(result.retryWith);
        setCanvasKey((key) => key + 1);
      }
      return;
    }
    engine.attach(result.renderer);
    const well = wellRef.current;
    if (well) {
      const rect = well.getBoundingClientRect();
      engine.resize(rect.width, rect.height, backingDpr());
    }
    void engine
      .restore((bytes, mimeType) => createImageBitmap(new Blob([bytes], { type: mimeType })))
      .catch(() => undefined);
    return () => engine.detach();
  }, [engine, rendererKind, canvasKey]);

  // ── Size: CSS box × DPR, or the exact device box where reported ──────
  useEffect(() => {
    const well = wellRef.current;
    if (!well || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[entries.length - 1];
      const dpr = backingDpr();
      const exact = dpr === (window.devicePixelRatio || 1) ? entry.devicePixelContentBoxSize?.[0] : undefined;
      engine.resize(
        entry.contentRect.width,
        entry.contentRect.height,
        dpr,
        exact ? { width: exact.inlineSize, height: exact.blockSize } : null,
      );
    });
    try {
      observer.observe(well, { box: "device-pixel-content-box" });
    } catch {
      // Safari: no device-pixel box; contentRect × DPR, rounded.
      observer.observe(well);
    }
    return () => observer.disconnect();
  }, [engine]);

  // ── Display settings ─────────────────────────────────────────────────
  useEffect(() => {
    if (themeState.tokens?.viewport) engine.setBackground(themeState.tokens.viewport);
    engine.setNight(themeState.theme === "night");
  }, [engine, themeState.tokens, themeState.theme]);

  useEffect(() => engine.setStretch(ui.stretch, ui.params), [engine, ui.stretch, ui.params]);

  useEffect(() => {
    engine.setFrozen(frozen, usePreviewServiceStore.getState().frameShown);
  }, [engine, frozen]);

  // A held frame never outlives a camera that went away or needs a reconnect.
  const unfreeze = useObserveStore((s) => s.unfreeze);
  useEffect(() => {
    if (frozen && !state.showFrame) unfreeze();
  }, [frozen, state.showFrame, unfreeze]);

  useEffect(() => engine.setPinned(ui.pinned), [engine, ui.pinned]);

  useLayoutEffect(() => {
    engine.setOverlayTargets(overlayImageRef.current, overlayPinRef.current);
  }, [engine]);

  // ── Actions for the toolbar and the Focus tab ────────────────────────
  const registerViewer = useObserveStore((s) => s.registerViewer);
  useEffect(() => {
    registerViewer({
      fit: () => engine.fit(),
      actual: () => engine.actual(),
      zoomIn: () => engine.step(1),
      zoomOut: () => engine.step(-1),
      loupe: (zoom) => {
        useObserveStore.getState().setLoupeZoom(zoom);
        engine.loupe(zoom, useObserveStore.getState().pinned);
      },
      save: () => savePreview(engine),
      displayedFrame: () => engine.displayedFrame(),
      boostParams: () => engine.boostParams(),
    });
    return () => registerViewer(null);
  }, [engine, registerViewer]);

  // Entering Focus mode starts at Fit; the loupe buttons zoom from there.
  useEffect(() => {
    if (mode === "focus") useObserveStore.getState().setLoupeZoom("fit");
  }, [mode]);

  // ── Wheel (non-passive, so the page does not scroll) ─────────────────
  useEffect(() => {
    const well = wellRef.current;
    if (!well) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = well.getBoundingClientRect();
      engine.zoomBy(wheelFactor(event.deltaY, event.deltaMode), { x: event.clientX - rect.left, y: event.clientY - rect.top });
    };
    well.addEventListener("wheel", onWheel, { passive: false });
    return () => well.removeEventListener("wheel", onWheel);
  }, [engine]);

  // ── Pointer gestures ─────────────────────────────────────────────────
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const drag = useRef<DragState | null>(null);
  const pinch = useRef<PinchState | null>(null);
  const lastTap = useRef<{ at: number; x: number; y: number } | null>(null);

  const local = (event: { clientX: number; clientY: number }) => {
    const rect = wellRef.current?.getBoundingClientRect();
    return { x: event.clientX - (rect?.left ?? 0), y: event.clientY - (rect?.top ?? 0) };
  };

  const pinchOf = (): PinchState | null => {
    const [a, b] = [...pointers.current.values()];
    if (!a || !b) return null;
    return { distance: Math.hypot(a.x - b.x, a.y - b.y), midX: (a.x + b.x) / 2, midY: (a.y + b.y) / 2 };
  };

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    // Capturing a child button's pointer would retarget its click to the
    // viewport (e.g. Start live view when there is no image yet).
    if (!state.showFrame || (event.pointerType === "mouse" && event.button !== 0)) return;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic or already-released pointer.
    }
    const p = local(event);
    pointers.current.set(event.pointerId, p);
    if (pointers.current.size >= 2) {
      drag.current = null;
      pinch.current = pinchOf();
    } else {
      drag.current = { lastX: p.x, lastY: p.y, moved: 0 };
    }
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const p = local(event);
    if (pointers.current.has(event.pointerId)) {
      pointers.current.set(event.pointerId, p);
      if (pinch.current && pointers.current.size >= 2) {
        const next = pinchOf();
        if (next && pinch.current.distance > 0) {
          engine.zoomBy(next.distance / pinch.current.distance, { x: next.midX, y: next.midY });
          engine.pan(next.midX - pinch.current.midX, next.midY - pinch.current.midY);
          pinch.current = next;
        }
      } else if (drag.current) {
        const dx = p.x - drag.current.lastX;
        const dy = p.y - drag.current.lastY;
        drag.current.moved += Math.abs(dx) + Math.abs(dy);
        drag.current.lastX = p.x;
        drag.current.lastY = p.y;
        if (drag.current.moved > DRAG_THRESHOLD_PX) engine.pan(dx, dy);
      }
    }
    if (event.pointerType === "mouse") engine.pointer(p.x, p.y);
  };

  const endPointer = (event: PointerEvent<HTMLDivElement>, cancelled: boolean) => {
    const p = local(event);
    const wasTap = !cancelled && drag.current !== null && drag.current.moved <= DRAG_THRESHOLD_PX && pointers.current.size === 1;
    pointers.current.delete(event.pointerId);
    drag.current = null;
    if (pointers.current.size < 2) pinch.current = null;
    if (pointers.current.size === 1) {
      const [rest] = [...pointers.current.values()];
      drag.current = { lastX: rest.x, lastY: rest.y, moved: DRAG_THRESHOLD_PX + 1 };
    }
    if (!wasTap) return;
    const point = engine.imagePoint(p.x, p.y);
    if (point) useObserveStore.getState().setPinned(point);
    if (event.pointerType !== "mouse") {
      const previous = lastTap.current;
      const now = event.timeStamp;
      if (previous && now - previous.at < DOUBLE_TAP_MS && Math.hypot(p.x - previous.x, p.y - previous.y) < DOUBLE_TAP_PX) {
        lastTap.current = null;
        engine.toggleFitActual(p);
      } else {
        lastTap.current = { at: now, x: p.x, y: p.y };
      }
    }
  };

  // ── Keys on the focused viewport (plan 5.7) ──────────────────────────
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    const key = viewportKey(event, characterShortcuts);
    if (!key) return;
    const store = useObserveStore.getState();
    switch (key) {
      case "fit":
        engine.fit();
        break;
      case "actual":
        engine.actual();
        break;
      case "step-in":
        engine.step(1);
        break;
      case "step-out":
        engine.step(-1);
        break;
      case "freeze":
        if (store.frozenAt !== null || engine.hasImage()) store.toggleFreeze(Date.now());
        break;
      case "stretch":
        if (engine.rendererKind() === "webgl2") store.setStretch(nextStretch(store.stretch));
        break;
      case "crosshair":
        store.toggleCrosshair();
        break;
    }
    event.preventDefault();
  };

  return (
    <div
      ref={wellRef}
      data-slot="image-viewport"
      data-theme={wellTheme}
      data-state={state.id}
      data-renderer={image.renderer ?? rendererKind}
      tabIndex={0}
      role="group"
      aria-roledescription="image viewport"
      aria-label={mode === "focus" ? "Focus loupe" : "Live view"}
      aria-keyshortcuts={VIEWPORT_KEYSHORTCUTS}
      onKeyDown={onKeyDown}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={(event) => endPointer(event, false)}
      onPointerCancel={(event) => endPointer(event, true)}
      onPointerLeave={(event) => {
        if (event.pointerType === "mouse") engine.pointer(null);
      }}
      onDoubleClick={(event) => { if (state.showFrame) engine.toggleFitActual(local(event)); }}
      className={cn(
        "relative min-h-0 min-w-0 flex-1 touch-none overflow-hidden bg-viewport text-well-fg select-none",
        "focus-visible:outline-solid focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring",
      )}
    >
      <CrashProbe />
      {rendererKind === "webgl2" ? (
        <canvas
          key={`webgl2-${canvasKey}`}
          ref={canvasRef}
          data-night="shader"
          aria-hidden="true"
          className={cn("absolute inset-0 size-full", !state.showFrame && "invisible")}
        />
      ) : (
        <canvas
          key={`canvas2d-${canvasKey}`}
          ref={canvasRef}
          aria-hidden="true"
          className={cn("absolute inset-0 size-full", !state.showFrame && "invisible")}
        />
      )}
      <ViewportOverlays
        imageRef={overlayImageRef}
        pinRef={overlayPinRef}
        width={image.width}
        height={image.height}
        crosshair={ui.crosshair}
        grid={ui.grid}
        radius={ui.radius}
        pinned={ui.pinned !== null}
        visible={state.showFrame}
      />
      <ViewportHud
        showFrame={state.showFrame}
        banners={banners}
        mono16={status?.camera?.latest_frame?.format === "Mono16"}
        liveStretch={liveStretch}
        simulated={simulated}
        extra={hudExtra}
        now={now}
      />
      {!state.showFrame ? (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center overflow-auto p-4">
          <ViewportMessage state={state} camera={camera} />
        </div>
      ) : null}
    </div>
  );
}
