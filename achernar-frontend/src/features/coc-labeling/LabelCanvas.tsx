/**
 * The native image in a dark well with the reviewer's label overlay, zoom and
 * pan, and the brush, polygon and lasso tools. Pixel work happens in
 * LabelEditor; this component only maps pointer input to image coordinates
 * and draws. React state is not updated per pointer move.
 */
import { useEffect, useImperativeHandle, useRef, type PointerEvent as ReactPointerEvent, type Ref } from "react";
import type { EditOutcome, LabelEditor } from "./editor";
import { fullRect, REGION_OUT, type Point, type Rect } from "./layers";
import { composeOverlay, cssColor, readPalette, type OverlayPalette } from "./overlay";
import { paintInfo, type ToolState } from "./tools";
import { clampScale, fitView, imageToScreen, screenToImage, stepZoom, wheelFactor, zoomAbout, type View } from "./view";

export interface CanvasHandle {
  fit(): void;
  actual(): void;
  zoomStep(direction: 1 | -1): void;
  closePolygon(): void;
  cancelPolygon(): void;
  removeLastPoint(): void;
}

interface Props {
  ref?: Ref<CanvasHandle>;
  image: ImageBitmap;
  editor: LabelEditor;
  tools: ToolState;
  /** Why the current paint cannot be applied (read-only, no region yet), or null. */
  blockReason: string | null;
  onEdit: (outcome: EditOutcome) => void;
  onBlocked: (reason: string) => void;
  onZoom: (deviceZoom: number) => void;
  onPolygonChange: (points: number) => void;
}

type Drag = { kind: "pan"; start: Point; view: View } | { kind: "stroke" } | { kind: "lasso" };

interface Internal {
  view: View | null;
  fit: boolean;
  dpr: number;
  cssWidth: number;
  cssHeight: number;
  hover: Point | null;
  polygon: Point[];
  lasso: Point[] | null;
  drag: Drag | null;
  space: boolean;
  frame: number;
  palette: OverlayPalette | null;
  overlay: HTMLCanvasElement | null;
  repaintOverlay: (() => void) | null;
}

const LABEL_NAMES: Record<number, string> = { 0: "sky (0)", 1: "cloud (1)", 2: "contamination (2)", 255: "unknown (255)" };

function isTextTarget(target: EventTarget | null): boolean {
  return target instanceof HTMLElement
    && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(target.tagName));
}

export function LabelCanvas({ ref, image, editor, tools, blockReason, onEdit, onBlocked, onZoom, onPolygonChange }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const readoutRef = useRef<HTMLSpanElement>(null);
  const internal = useRef<Internal>({
    view: null, fit: true, dpr: 1, cssWidth: 0, cssHeight: 0, hover: null, polygon: [], lasso: null,
    drag: null, space: false, frame: 0, palette: null, overlay: null, repaintOverlay: null,
  });
  const latest = useRef({ image, editor, tools, blockReason, onEdit, onBlocked, onZoom, onPolygonChange });
  const actions = useRef<{ schedule: () => void; reportZoom: () => void; applyFit: () => void; closePolygon: () => void } | null>(null);

  // Keep handlers that outlive a render (wheel, rAF, imperative handle) on current props.
  useEffect(() => {
    latest.current = { image, editor, tools, blockReason, onEdit, onBlocked, onZoom, onPolygonChange };
  });

  // Drawing, scheduled once per animation frame.
  useEffect(() => {
    const s = internal.current;
    const draw = () => {
      s.frame = 0;
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      const { image: bitmap, tools: t } = latest.current;
      if (!canvas || !ctx || !s.view || !s.palette) return;
      const { dpr, view, palette } = s;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = cssColor(palette.well);
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.setTransform(dpr * view.scale, 0, 0, dpr * view.scale, dpr * view.x, dpr * view.y);
      ctx.imageSmoothingEnabled = view.scale * dpr < 1;
      ctx.drawImage(bitmap, 0, 0);
      if (s.overlay && t.opacity > 0) {
        ctx.globalAlpha = t.opacity;
        ctx.drawImage(s.overlay, 0, 0);
        ctx.globalAlpha = 1;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const ink = cssColor(palette.ink);
      const shade = cssColor(palette.well, 0.9);
      const tracePath = (points: Point[], close: boolean) => {
        ctx.beginPath();
        points.forEach((p, i) => {
          const q = imageToScreen(view, p.x, p.y);
          if (i === 0) ctx.moveTo(q.x, q.y);
          else ctx.lineTo(q.x, q.y);
        });
        if (close) ctx.closePath();
        else if (s.hover) ctx.lineTo(s.hover.x, s.hover.y);
        ctx.lineWidth = 3;
        ctx.strokeStyle = shade;
        ctx.stroke();
        ctx.lineWidth = 1;
        ctx.strokeStyle = ink;
        ctx.stroke();
      };
      if (s.polygon.length) {
        tracePath(s.polygon, false);
        s.polygon.forEach((p, i) => {
          const q = imageToScreen(view, p.x, p.y);
          const size = i === 0 ? 8 : 5;
          ctx.fillStyle = shade;
          ctx.fillRect(q.x - size / 2 - 1, q.y - size / 2 - 1, size + 2, size + 2);
          ctx.fillStyle = ink;
          ctx.fillRect(q.x - size / 2, q.y - size / 2, size, size);
        });
      }
      if (s.lasso && s.lasso.length > 1) tracePath(s.lasso, true);
      if (s.hover && t.tool === "brush" && s.drag?.kind !== "pan" && !s.space) {
        const radius = Math.max(1, (t.brushSize * view.scale) / 2);
        ctx.beginPath();
        ctx.arc(s.hover.x, s.hover.y, radius, 0, Math.PI * 2);
        ctx.lineWidth = 3;
        ctx.strokeStyle = shade;
        ctx.stroke();
        ctx.lineWidth = 1;
        ctx.strokeStyle = ink;
        ctx.stroke();
      }
    };
    const schedule = () => {
      if (!s.frame) s.frame = requestAnimationFrame(draw);
    };
    const reportZoom = () => {
      if (s.view) latest.current.onZoom(s.view.scale * s.dpr);
    };
    const applyFit = () => {
      const { image: bitmap } = latest.current;
      if (!s.cssWidth || !s.cssHeight) return;
      s.view = fitView(bitmap.width, bitmap.height, s.cssWidth, s.cssHeight);
      s.fit = true;
      reportZoom();
    };
    const closePolygon = () => {
      const { editor: current, tools: t, blockReason: blocked, onEdit: edited, onBlocked: refused } = latest.current;
      if (s.polygon.length < 3) return;
      if (blocked) {
        refused(blocked);
        return;
      }
      const info = paintInfo(t.paint);
      const points = s.polygon;
      s.polygon = [];
      latest.current.onPolygonChange(0);
      edited(current.polygon(info.layer, info.value, points, `${info.label} polygon`));
      schedule();
    };
    actions.current = { schedule, reportZoom, applyFit, closePolygon };
    return () => {
      if (s.frame) cancelAnimationFrame(s.frame);
      s.frame = 0;
      actions.current = null;
    };
  }, []);

  // Theme palette: read once and again whenever the theme attribute changes.
  useEffect(() => {
    const s = internal.current;
    const root = document.documentElement;
    s.palette = readPalette(root);
    const observer = new MutationObserver(() => {
      s.palette = readPalette(root);
      s.repaintOverlay?.();
    });
    observer.observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, []);

  // Backing store follows the container size and device pixel ratio.
  useEffect(() => {
    const s = internal.current;
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;
    const observer = new ResizeObserver(() => {
      const box = container.getBoundingClientRect();
      s.cssWidth = box.width;
      s.cssHeight = box.height;
      s.dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(box.width * s.dpr));
      canvas.height = Math.max(1, Math.round(box.height * s.dpr));
      if (s.fit || !s.view) actions.current?.applyFit();
      actions.current?.schedule();
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  // A new sample: overlay buffer, full repaint, fit, and live pixel updates.
  useEffect(() => {
    const s = internal.current;
    const overlay = document.createElement("canvas");
    overlay.width = editor.width;
    overlay.height = editor.height;
    const ctx = overlay.getContext("2d");
    if (!ctx) return;
    const data = ctx.createImageData(editor.width, editor.height);
    const paint = (rect: Rect) => {
      if (!s.palette) return;
      composeOverlay(editor.layers, s.palette, rect, data.data);
      ctx.putImageData(data, 0, 0, rect.x0, rect.y0, rect.x1 - rect.x0, rect.y1 - rect.y0);
      actions.current?.schedule();
    };
    s.overlay = overlay;
    s.repaintOverlay = () => paint(fullRect(editor));
    s.polygon = [];
    s.lasso = null;
    s.drag = null;
    s.repaintOverlay();
    actions.current?.applyFit();
    actions.current?.schedule();
    latest.current.onPolygonChange(0);
    const off = editor.onPixels(paint);
    return () => {
      off();
      s.overlay = null;
      s.repaintOverlay = null;
    };
  }, [editor]);

  useEffect(() => {
    actions.current?.schedule();
  }, [image, tools.opacity, tools.brushSize, tools.tool]);

  // Changing tool abandons an unfinished polygon.
  useEffect(() => {
    const s = internal.current;
    if (tools.tool !== "polygon" && s.polygon.length) {
      s.polygon = [];
      latest.current.onPolygonChange(0);
      actions.current?.schedule();
    }
  }, [tools.tool]);

  // Wheel zoom about the cursor (non-passive so the page does not scroll).
  useEffect(() => {
    const s = internal.current;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      if (!s.view) return;
      const box = canvas.getBoundingClientRect();
      const scale = clampScale(s.view.scale * wheelFactor(event.deltaY, event.deltaMode), s.dpr);
      s.view = zoomAbout(s.view, scale, event.clientX - box.left, event.clientY - box.top);
      s.fit = false;
      actions.current?.reportZoom();
      actions.current?.schedule();
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, []);

  // Hold Space to pan with any tool.
  useEffect(() => {
    const s = internal.current;
    const setSpace = (down: boolean) => {
      s.space = down;
      if (canvasRef.current) canvasRef.current.style.cursor = down ? "grab" : "";
      actions.current?.schedule();
    };
    const onDown = (event: KeyboardEvent) => {
      if (event.key !== " " || isTextTarget(event.target)) return;
      event.preventDefault();
      if (!s.space) setSpace(true);
    };
    const onUp = (event: KeyboardEvent) => {
      if (event.key === " " && s.space) setSpace(false);
    };
    const onBlur = () => s.space && setSpace(false);
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  useImperativeHandle(ref, () => {
    const s = internal.current;
    const zoomTo = (deviceZoom: number) => {
      if (!s.view) return;
      const anchor = s.hover ?? { x: s.cssWidth / 2, y: s.cssHeight / 2 };
      s.view = zoomAbout(s.view, clampScale(deviceZoom / s.dpr, s.dpr), anchor.x, anchor.y);
      s.fit = false;
      actions.current?.reportZoom();
      actions.current?.schedule();
    };
    return {
      fit: () => {
        actions.current?.applyFit();
        actions.current?.schedule();
      },
      actual: () => zoomTo(1),
      zoomStep: (direction) => s.view && zoomTo(stepZoom(s.view.scale * s.dpr, direction)),
      closePolygon: () => actions.current?.closePolygon(),
      cancelPolygon: () => {
        s.polygon = [];
        latest.current.onPolygonChange(0);
        actions.current?.schedule();
      },
      removeLastPoint: () => {
        s.polygon.pop();
        latest.current.onPolygonChange(s.polygon.length);
        actions.current?.schedule();
      },
    };
  }, []);

  const local = (event: { clientX: number; clientY: number }): Point => {
    const box = canvasRef.current!.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  };

  const updateReadout = (screen: Point | null) => {
    const s = internal.current;
    const out = readoutRef.current;
    if (!out) return;
    if (!screen || !s.view) {
      out.textContent = "—";
      return;
    }
    const p = screenToImage(s.view, screen.x, screen.y);
    const x = Math.floor(p.x);
    const y = Math.floor(p.y);
    if (x < 0 || y < 0 || x >= editor.width || y >= editor.height) {
      out.textContent = "Outside the image";
      return;
    }
    const i = y * editor.width + x;
    const region = editor.layers.region[i] === REGION_OUT ? "outside region" : "inside region";
    const mask = editor.layers.mask[i];
    out.textContent = `x ${x}, y ${y} · ${region} · ${LABEL_NAMES[mask] ?? `invalid (${mask})`}`;
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const s = internal.current;
    if (!s.view) return;
    const p = local(event);
    s.hover = p;
    if (event.button === 1 || (event.button === 0 && (tools.tool === "pan" || s.space))) {
      event.preventDefault();
      s.drag = { kind: "pan", start: p, view: s.view };
      event.currentTarget.setPointerCapture(event.pointerId);
      event.currentTarget.style.cursor = "grabbing";
      return;
    }
    if (event.button !== 0) return;
    if (blockReason) {
      onBlocked(blockReason);
      return;
    }
    const at = screenToImage(s.view, p.x, p.y);
    const info = paintInfo(tools.paint);
    if (tools.tool === "brush") {
      editor.beginStroke(info.layer, info.value, at, tools.brushSize, `${info.label} brush`);
      s.drag = { kind: "stroke" };
      event.currentTarget.setPointerCapture(event.pointerId);
    } else if (tools.tool === "lasso") {
      s.lasso = [at];
      s.drag = { kind: "lasso" };
      event.currentTarget.setPointerCapture(event.pointerId);
    } else if (tools.tool === "polygon") {
      const first = s.polygon[0];
      const firstOnScreen = first ? imageToScreen(s.view, first.x, first.y) : null;
      if (s.polygon.length >= 3 && firstOnScreen && Math.hypot(firstOnScreen.x - p.x, firstOnScreen.y - p.y) <= 8) {
        actions.current?.closePolygon();
      } else {
        s.polygon.push(at);
        onPolygonChange(s.polygon.length);
      }
    }
    actions.current?.schedule();
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const s = internal.current;
    if (!s.view) return;
    const p = local(event);
    s.hover = p;
    updateReadout(p);
    const drag = s.drag;
    if (drag?.kind === "pan") {
      s.view = { ...drag.view, x: drag.view.x + p.x - drag.start.x, y: drag.view.y + p.y - drag.start.y };
      s.fit = false;
    } else if (drag?.kind === "stroke") {
      const events = event.nativeEvent.getCoalescedEvents?.() ?? [];
      for (const e of events.length ? events : [event.nativeEvent]) {
        const q = local(e);
        editor.extendStroke(screenToImage(s.view, q.x, q.y));
      }
    } else if (drag?.kind === "lasso" && s.lasso) {
      const last = imageToScreen(s.view, s.lasso[s.lasso.length - 1].x, s.lasso[s.lasso.length - 1].y);
      if (Math.hypot(last.x - p.x, last.y - p.y) >= 2) s.lasso.push(screenToImage(s.view, p.x, p.y));
    }
    actions.current?.schedule();
  };

  const finish = (event: ReactPointerEvent<HTMLCanvasElement>, cancelled: boolean) => {
    const s = internal.current;
    const drag = s.drag;
    s.drag = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    event.currentTarget.style.cursor = s.space ? "grab" : "";
    if (drag?.kind === "stroke") {
      if (cancelled) editor.cancelStroke();
      else onEdit(editor.endStroke());
    } else if (drag?.kind === "lasso") {
      const points = s.lasso ?? [];
      s.lasso = null;
      if (!cancelled && points.length >= 3) {
        const info = paintInfo(tools.paint);
        onEdit(editor.polygon(info.layer, info.value, points, `${info.label} lasso`));
      }
    }
    actions.current?.schedule();
  };

  const onPointerLeave = () => {
    const s = internal.current;
    if (s.drag) return;
    s.hover = null;
    updateReadout(null);
    actions.current?.schedule();
  };

  const onDoubleClick = () => {
    if (tools.tool === "polygon") actions.current?.closePolygon();
  };

  const cursor = tools.tool === "pan" ? "cursor-grab" : blockReason ? "cursor-not-allowed" : "cursor-crosshair";
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      <div ref={containerRef} className="relative min-h-0 flex-1 overflow-hidden bg-viewport">
        <canvas ref={canvasRef} tabIndex={0} aria-label="Native image with your label overlay"
          className={`absolute inset-0 size-full touch-none ${cursor}`}
          onPointerDown={onPointerDown} onPointerMove={onPointerMove}
          onPointerUp={(e) => finish(e, false)} onPointerCancel={(e) => finish(e, true)}
          onPointerLeave={onPointerLeave} onDoubleClick={onDoubleClick}
          onContextMenu={(e) => e.preventDefault()} />
      </div>
      <div className="flex h-6 shrink-0 items-center gap-3 border-t border-border bg-surface-1 px-2 font-mono text-sm text-fg-secondary">
        <span ref={readoutRef}>—</span>
      </div>
    </div>
  );
}
