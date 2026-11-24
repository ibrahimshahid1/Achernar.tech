/*
 * Zoom and pan for the image viewport (redesign plan 6.1.2 "Zoom and pan").
 *
 * A view maps image pixels to CSS pixels inside the well:
 *   screen = image × scale + (x, y)
 * "100%" means one image pixel per device pixel, so the device zoom is
 * scale × devicePixelRatio and 100% is scale = 1 / dpr. Fit is a sticky mode:
 * it is recomputed whenever the well or the frame changes size, and ends on a
 * manual zoom or pan. Pure: no DOM.
 */

export interface View {
  /** CSS px per image px. */
  scale: number;
  /** CSS px offset of the image origin inside the well. */
  x: number;
  y: number;
}

export interface Size {
  width: number;
  height: number;
}

export interface ViewState {
  view: View;
  /** Fit is sticky until a manual zoom or pan. */
  fit: boolean;
}

/** The fixed steps, in device zoom (plan 6.1.2). */
export const ZOOM_STEPS = [0.25, 0.5, 1, 2, 4, 8] as const;
export const MAX_DEVICE_ZOOM = 8;
export const MIN_DEVICE_ZOOM = 0.25;
/** The loupe's centre zooms in Focus mode (plan 6.1.9). */
export const LOUPE_ZOOMS = [2, 4] as const;

const EPSILON = 1e-6;

function valid(size: Size): boolean {
  return size.width > 0 && size.height > 0 && Number.isFinite(size.width) && Number.isFinite(size.height);
}

/** The image contained in the well, centred. */
export function fitView(image: Size, well: Size): View {
  if (!valid(image) || !valid(well)) return { scale: 1, x: 0, y: 0 };
  const scale = Math.min(well.width / image.width, well.height / image.height);
  return { scale, x: (well.width - image.width * scale) / 2, y: (well.height - image.height * scale) / 2 };
}

export function deviceZoom(view: View, dpr: number): number {
  return view.scale * dpr;
}

/** The zoom range: never smaller than both Fit and 25%, never above 800%. */
export function clampDeviceZoom(zoom: number, fitZoom: number): number {
  const min = Math.min(MIN_DEVICE_ZOOM, fitZoom);
  return Math.min(MAX_DEVICE_ZOOM, Math.max(min, zoom));
}

/**
 * Keeps the image on screen. Along an axis where the scaled image is smaller
 * than the well it stays inside the well; where it is larger, no empty margin
 * opens at either edge.
 */
export function clampView(view: View, image: Size, well: Size): View {
  if (!valid(image) || !valid(well)) return view;
  const clampAxis = (offset: number, imageLength: number, wellLength: number) => {
    const scaled = imageLength * view.scale;
    if (scaled <= wellLength) return Math.min(wellLength - scaled, Math.max(0, offset));
    return Math.min(0, Math.max(wellLength - scaled, offset));
  };
  return { scale: view.scale, x: clampAxis(view.x, image.width, well.width), y: clampAxis(view.y, image.height, well.height) };
}

/** Zoom to `scale`, keeping the image point under (sx, sy) where it is on screen. */
export function zoomAbout(view: View, scale: number, sx: number, sy: number): View {
  const ix = (sx - view.x) / view.scale;
  const iy = (sy - view.y) / view.scale;
  return { scale, x: sx - ix * scale, y: sy - iy * scale };
}

/** Put image point (ix, iy) at the well's centre at `scale`. */
export function centreOn(ix: number, iy: number, scale: number, well: Size): View {
  return { scale, x: well.width / 2 - ix * scale, y: well.height / 2 - iy * scale };
}

export function screenToImage(view: View, sx: number, sy: number): { x: number; y: number } {
  return { x: (sx - view.x) / view.scale, y: (sy - view.y) / view.scale };
}

export function imageToScreen(view: View, ix: number, iy: number): { x: number; y: number } {
  return { x: ix * view.scale + view.x, y: iy * view.scale + view.y };
}

/** The next fixed step strictly above (1) or below (−1) the current device zoom. */
export function stepZoom(current: number, direction: 1 | -1): number {
  if (direction > 0) return ZOOM_STEPS.find((s) => s > current + EPSILON) ?? MAX_DEVICE_ZOOM;
  for (let i = ZOOM_STEPS.length - 1; i >= 0; i -= 1) if (ZOOM_STEPS[i] < current - EPSILON) return ZOOM_STEPS[i];
  return MIN_DEVICE_ZOOM;
}

/** Multiplicative zoom for one wheel event (pixel, line or page deltas). */
export function wheelFactor(deltaY: number, deltaMode: number): number {
  const pixels = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY;
  return Math.exp(-Math.max(-400, Math.min(400, pixels)) * 0.002);
}

// ── State transitions (what the keys and buttons do) ─────────────────────

export interface ViewContext {
  image: Size;
  well: Size;
  dpr: number;
}

function manual(view: View, ctx: ViewContext): ViewState {
  return { view: clampView(view, ctx.image, ctx.well), fit: false };
}

/** F, Fit. */
export function toFit(ctx: ViewContext): ViewState {
  return { view: fitView(ctx.image, ctx.well), fit: true };
}

/** The view after the well or frame changed size: Fit stays Fit; a manual view keeps its scale. */
export function relayout(state: ViewState, ctx: ViewContext): ViewState {
  if (state.fit) return toFit(ctx);
  return manual(state.view, ctx);
}

/** A device zoom about a screen point (the well's centre when none is given). */
export function zoomTo(state: ViewState, zoom: number, ctx: ViewContext, at?: { x: number; y: number }): ViewState {
  const fitZoom = deviceZoom(fitView(ctx.image, ctx.well), ctx.dpr);
  const target = clampDeviceZoom(zoom, fitZoom) / ctx.dpr;
  const point = at ?? { x: ctx.well.width / 2, y: ctx.well.height / 2 };
  return manual(zoomAbout(state.view, target, point.x, point.y), ctx);
}

/** 1, 100% (1:1): one image pixel per device pixel. */
export function toActual(state: ViewState, ctx: ViewContext, at?: { x: number; y: number }): ViewState {
  return zoomTo(state, 1, ctx, at);
}

/** + and −: the next fixed step. */
export function toStep(state: ViewState, direction: 1 | -1, ctx: ViewContext, at?: { x: number; y: number }): ViewState {
  return zoomTo(state, stepZoom(deviceZoom(state.view, ctx.dpr), direction), ctx, at);
}

/** Double-click or double-tap: Fit ↔ 100%, about the pointer. */
export function toggleFitActual(state: ViewState, ctx: ViewContext, at?: { x: number; y: number }): ViewState {
  const atActual = Math.abs(deviceZoom(state.view, ctx.dpr) - 1) < 1e-3;
  if (state.fit || !atActual) return toActual(state, ctx, at);
  return toFit(ctx);
}

/** A drag: pans, and ends Fit. */
export function panBy(state: ViewState, dx: number, dy: number, ctx: ViewContext): ViewState {
  return manual({ ...state.view, x: state.view.x + dx, y: state.view.y + dy }, ctx);
}

/** The loupe: a centre zoom on the pinned point, or the frame's centre. */
export function toLoupe(zoom: number, ctx: ViewContext, centre?: { x: number; y: number } | null): ViewState {
  const point = centre ?? { x: ctx.image.width / 2, y: ctx.image.height / 2 };
  return manual(centreOn(point.x, point.y, zoom / ctx.dpr, ctx.well), ctx);
}

/** "100% (1:1)" at exactly one image pixel per device pixel, else "133%". */
export function formatZoom(zoom: number): string {
  if (!Number.isFinite(zoom) || zoom <= 0) return "—";
  if (Math.abs(zoom - 1) < 1e-3) return "100% (1:1)";
  const percent = zoom * 100;
  return `${percent >= 10 ? Math.round(percent) : percent.toFixed(1)}%`;
}

/** Nearest-neighbour sampling at 100% and above (plan 6.1.2). */
export function nearestSampling(zoom: number): boolean {
  return zoom >= 1 - 1e-3;
}
