/*
 * The viewer engine (plan 6.1.2): everything per frame or per pointer move,
 * kept out of React. It owns the renderer, the view (Fit, zoom, pan), freeze,
 * Boost's estimate, the overlay transform and the displayed frame's original
 * bytes (for Save, and to refill a replacement renderer).
 *
 *   onFrame → renderer.upload (synchronous; the service closes the bitmap)
 *   → one draw on the next animation frame.
 *
 * The HUD is published through a 4 Hz throttle; the cursor's pixel is read
 * only when the HUD flushes, so a pointer sweep costs at most four readbacks
 * a second. Upload and draw are wrapped in performance.measure entries
 * ("achernar:preview:upload", "achernar:preview:draw"), the plan 9.5 budget
 * of 4 ms per 960×640 frame on the laptop reference.
 */

import type { PreviewFrame, DecodedImage } from "@/lib/preview/previewService";
import type { DrawParams, FrameSource, ImageRenderer, RendererKind } from "@/lib/preview/renderer";
import type { FrameSampler } from "@/lib/preview/sampler";
import { BoostEstimator, type StretchMode, type StretchParams } from "@/lib/preview/stretch";
import { createThrottle, type Throttle } from "@/lib/preview/throttle";
import {
  deviceZoom,
  imageToScreen,
  nearestSampling,
  panBy,
  relayout,
  screenToImage,
  toActual,
  toFit,
  toggleFitActual,
  toLoupe,
  toStep,
  zoomTo,
  type Size,
  type ViewContext,
  type ViewState,
} from "@/lib/preview/view";
import { EMPTY_HUD, type ViewerHud } from "./hudStore";

export const MEASURE_UPLOAD = "achernar:preview:upload";
export const MEASURE_DRAW = "achernar:preview:draw";
/** Measures are cleared this often, so an hour of live view does not grow the timeline. */
const MEASURE_KEEP = 300;

export interface DisplayedFrame {
  bytes: ArrayBuffer;
  mimeType: string;
  timestampMs: number | undefined;
  receivedAt: number;
  width: number;
  height: number;
}

export interface EngineDeps {
  publishHud(hud: ViewerHud): void;
  sampler?: FrameSampler | null;
  monoNow?: () => number;
  requestFrame?: (callback: () => void) => number;
  cancelFrame?: (id: number) => void;
  measure?: (name: string, start: number, end: number) => void;
  clearMeasures?: (name: string) => void;
}

function defaultMeasure(name: string, start: number, end: number) {
  try {
    performance.measure(name, { start, end });
  } catch {
    // An engine without the User Timing L3 signature: skip the entry.
  }
}

function defaultClear(name: string) {
  try {
    performance.clearMeasures(name);
  } catch {
    // Nothing to clear.
  }
}

export class ViewerEngine {
  private renderer: ImageRenderer | null = null;
  private well: Size = { width: 0, height: 0 };
  private dpr = 1;
  private image: Size | null = null;
  private state: ViewState = { view: { scale: 1, x: 0, y: 0 }, fit: true };
  private frozen = false;
  private stretchMode: StretchMode = "off";
  private fixedStretch: StretchParams | null = null;
  private readonly boost = new BoostEstimator();
  private night = false;
  private background = "#000000";
  private displayed: DisplayedFrame | null = null;
  private shown = false;
  private overlayImage: SVGGElement | null = null;
  private overlayPin: SVGGElement | null = null;
  private pinned: { x: number; y: number } | null = null;
  private cursor: { x: number; y: number } | null = null;
  private rafId: number | null = null;
  private measured = 0;
  private readonly hud: Throttle;
  private readonly monoNow: () => number;
  private readonly requestFrame: (callback: () => void) => number;
  private readonly cancelFrame: (id: number) => void;
  private readonly measure: (name: string, start: number, end: number) => void;
  private readonly clearMeasures: (name: string) => void;
  private readonly sampler: FrameSampler | null;
  private readonly publishHud: (hud: ViewerHud) => void;
  /** Called after every view change, for the zoom readout outside the HUD. */
  onViewChange: (() => void) | null = null;

  constructor(deps: EngineDeps) {
    this.publishHud = deps.publishHud;
    this.sampler = deps.sampler ?? null;
    this.monoNow = deps.monoNow ?? (() => performance.now());
    this.requestFrame = deps.requestFrame ?? ((cb) => requestAnimationFrame(cb));
    this.cancelFrame = deps.cancelFrame ?? ((id) => cancelAnimationFrame(id));
    this.measure = deps.measure ?? defaultMeasure;
    this.clearMeasures = deps.clearMeasures ?? defaultClear;
    this.hud = createThrottle(() => this.publishHud(this.hudSnapshot()), undefined, this.monoNow);
  }

  // ── Renderer ───────────────────────────────────────────────────────────

  attach(renderer: ImageRenderer): void {
    this.renderer?.dispose();
    this.renderer = renderer;
    renderer.resize(Math.round(this.well.width * this.dpr), Math.round(this.well.height * this.dpr));
    this.boost.reset();
    this.hud.mark();
    this.scheduleDraw();
  }

  /** Refill a new renderer from the displayed frame's bytes (a WebGL context was lost, say). */
  async restore(decode: (bytes: ArrayBuffer, mimeType: string) => Promise<DecodedImage>): Promise<void> {
    const frame = this.displayed;
    const renderer = this.renderer;
    if (!frame || !renderer || renderer.hasFrame()) return;
    const image = await decode(frame.bytes, frame.mimeType);
    if (this.renderer === renderer && this.displayed === frame) {
      renderer.upload(image as unknown as FrameSource, frame.width, frame.height);
      this.scheduleDraw();
    }
    image.close?.();
  }

  detach(): void {
    if (this.rafId !== null) this.cancelFrame(this.rafId);
    this.rafId = null;
    this.renderer?.dispose();
    this.renderer = null;
    this.hud.cancel();
  }

  rendererKind(): RendererKind | null {
    return this.renderer?.kind ?? null;
  }

  // ── Frames ─────────────────────────────────────────────────────────────

  onFrame(frame: PreviewFrame): void {
    if (this.frozen || !this.renderer) return;
    const start = this.monoNow();
    this.renderer.upload(frame.image as unknown as FrameSource, frame.width, frame.height);
    const end = this.monoNow();
    this.measure(MEASURE_UPLOAD, start, end);
    if (!this.fixedStretch && this.stretchMode === "boost" && this.renderer.supportsStretch && this.sampler && this.boost.due(end)) {
      this.boost.update(this.sampler.sample(frame.image as unknown as FrameSource, frame.width, frame.height), end);
    }
    const resized = !this.image || this.image.width !== frame.width || this.image.height !== frame.height;
    this.image = { width: frame.width, height: frame.height };
    this.displayed = {
      bytes: frame.bytes,
      mimeType: frame.mimeType,
      timestampMs: frame.timestampMs,
      receivedAt: frame.receivedAt,
      width: frame.width,
      height: frame.height,
    };
    this.shown = true;
    if (resized) this.apply(relayout(this.state, this.context()));
    this.hud.mark();
    this.scheduleDraw();
  }

  onClear(): void {
    if (this.frozen) return;
    this.renderer?.clear();
    this.shown = false;
    this.displayed = null;
    this.hud.mark();
    this.scheduleDraw();
  }

  hasImage(): boolean {
    return this.shown;
  }

  displayedFrame(): DisplayedFrame | null {
    return this.shown ? this.displayed : null;
  }

  /** Unfreezing while the stream has no fresh frame clears the held one. */
  setFrozen(frozen: boolean, streamHasFrame: boolean): void {
    if (this.frozen === frozen) return;
    this.frozen = frozen;
    if (!frozen && !streamHasFrame) this.onClear();
  }

  // ── Display settings ───────────────────────────────────────────────────

  boostParams() {
    return this.boost.params();
  }

  setStretch(mode: StretchMode, fixed: StretchParams | null = null): void {
    if (mode === this.stretchMode && fixed === this.fixedStretch) return;
    if (mode !== this.stretchMode) this.boost.reset();
    this.stretchMode = mode;
    this.fixedStretch = fixed;
    this.hud.mark();
    this.scheduleDraw();
  }

  setNight(night: boolean): void {
    if (night === this.night) return;
    this.night = night;
    this.scheduleDraw();
  }

  setBackground(hex: string): void {
    if (!hex || hex === this.background) return;
    this.background = hex;
    this.scheduleDraw();
  }

  setOverlayTargets(image: SVGGElement | null, pin: SVGGElement | null): void {
    this.overlayImage = image;
    this.overlayPin = pin;
    this.scheduleDraw();
  }

  setPinned(point: { x: number; y: number } | null): void {
    this.pinned = point;
    this.hud.mark();
    this.scheduleDraw();
  }

  stretchParams(): StretchParams | null {
    if (!this.renderer?.supportsStretch || this.stretchMode === "off") return null;
    return this.fixedStretch ?? (this.stretchMode === "boost" ? this.boost.params() : null);
  }

  // ── Layout and view ────────────────────────────────────────────────────

  /** The well in CSS px; the backing store is CSS × DPR (or the exact device box when known). */
  resize(width: number, height: number, dpr: number, device?: { width: number; height: number } | null): void {
    this.well = { width: Math.max(0, width), height: Math.max(0, height) };
    this.dpr = dpr > 0 && Number.isFinite(dpr) ? dpr : 1;
    const backingWidth = device?.width ?? Math.round(this.well.width * this.dpr);
    const backingHeight = device?.height ?? Math.round(this.well.height * this.dpr);
    this.renderer?.resize(backingWidth, backingHeight);
    this.apply(relayout(this.state, this.context()));
    this.scheduleDraw();
  }

  private context(): ViewContext {
    return { image: this.image ?? { width: 0, height: 0 }, well: this.well, dpr: this.dpr };
  }

  private apply(next: ViewState): void {
    this.state = next;
    this.hud.mark();
    this.onViewChange?.();
    this.scheduleDraw();
  }

  private ready(): boolean {
    return this.image !== null && this.well.width > 0 && this.well.height > 0;
  }

  fit(): void {
    this.apply(this.ready() ? toFit(this.context()) : { ...this.state, fit: true });
  }

  actual(at?: { x: number; y: number }): void {
    if (this.ready()) this.apply(toActual(this.state, this.context(), at));
  }

  step(direction: 1 | -1, at?: { x: number; y: number }): void {
    if (this.ready()) this.apply(toStep(this.state, direction, this.context(), at));
  }

  zoomBy(factor: number, at: { x: number; y: number }): void {
    if (!this.ready()) return;
    this.apply(zoomTo(this.state, deviceZoom(this.state.view, this.dpr) * factor, this.context(), at));
  }

  pan(dx: number, dy: number): void {
    if (this.ready()) this.apply(panBy(this.state, dx, dy, this.context()));
  }

  toggleFitActual(at?: { x: number; y: number }): void {
    if (this.ready()) this.apply(toggleFitActual(this.state, this.context(), at));
  }

  loupe(zoom: "fit" | number, centre?: { x: number; y: number } | null): void {
    if (zoom === "fit") this.fit();
    else if (this.ready()) this.apply(toLoupe(zoom, this.context(), centre));
  }

  zoom(): number | null {
    return this.image ? deviceZoom(this.state.view, this.dpr) : null;
  }

  isFit(): boolean {
    return this.state.fit;
  }

  /** Image px under a point of the well (CSS px), or null off the frame. */
  imagePoint(sx: number, sy: number): { x: number; y: number } | null {
    if (!this.image) return null;
    const p = screenToImage(this.state.view, sx, sy);
    const x = Math.floor(p.x);
    const y = Math.floor(p.y);
    return x >= 0 && y >= 0 && x < this.image.width && y < this.image.height ? { x, y } : null;
  }

  // ── Cursor ─────────────────────────────────────────────────────────────

  pointer(sx: number | null, sy?: number): void {
    this.cursor = sx === null || sy === undefined ? null : { x: sx, y: sy };
    this.hud.mark();
  }

  private hudSnapshot(): ViewerHud {
    const point = this.cursor && this.shown ? this.imagePoint(this.cursor.x, this.cursor.y) : null;
    const frame = this.shown ? this.displayed : null;
    return {
      ...EMPTY_HUD,
      zoom: this.zoom(),
      fit: this.state.fit,
      cursor: point ? { ...point, rgb: this.renderer?.readPixel(point.x, point.y) ?? null } : null,
      pinnedRgb: frame && this.pinned ? this.renderer?.readPixel(this.pinned.x, this.pinned.y) ?? null : null,
      renderer: this.renderer?.kind ?? null,
      boost: this.stretchMode === "boost" ? this.boost.status() : null,
      hasImage: this.shown,
      frameTimestampMs: frame?.timestampMs ?? null,
      frameReceivedAt: frame?.receivedAt ?? null,
      imageWidth: this.image?.width ?? null,
      imageHeight: this.image?.height ?? null,
    };
  }

  // ── Drawing ────────────────────────────────────────────────────────────

  scheduleDraw(): void {
    if (this.rafId !== null) return;
    this.rafId = this.requestFrame(() => {
      this.rafId = null;
      this.draw();
    });
  }

  drawParams(): DrawParams {
    const { view } = this.state;
    const zoom = deviceZoom(view, this.dpr);
    return {
      scale: zoom,
      offsetX: view.x * this.dpr,
      offsetY: view.y * this.dpr,
      background: this.background,
      nearest: nearestSampling(zoom),
      stretch: this.stretchParams(),
      night: this.night,
    };
  }

  draw(): void {
    const renderer = this.renderer;
    if (renderer) {
      const start = this.monoNow();
      renderer.draw(this.drawParams());
      const end = this.monoNow();
      if (this.shown) {
        this.measure(MEASURE_DRAW, start, end);
        this.measured += 1;
        if (this.measured >= MEASURE_KEEP) {
          this.measured = 0;
          this.clearMeasures(MEASURE_UPLOAD);
          this.clearMeasures(MEASURE_DRAW);
        }
      }
    }
    const { view } = this.state;
    this.overlayImage?.setAttribute("transform", `matrix(${view.scale} 0 0 ${view.scale} ${view.x} ${view.y})`);
    if (this.overlayPin) {
      if (this.pinned) {
        const p = imageToScreen(view, this.pinned.x + 0.5, this.pinned.y + 0.5);
        this.overlayPin.setAttribute("transform", `translate(${p.x} ${p.y})`);
      }
    }
  }
}
