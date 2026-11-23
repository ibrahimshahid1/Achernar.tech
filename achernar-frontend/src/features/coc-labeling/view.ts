/**
 * Zoom and pan for the native image. A view maps image pixels to CSS pixels:
 * screen = image * scale + (x, y). "100%" means one image pixel per device
 * pixel (redesign plan 6.1.2), so device zoom = scale * devicePixelRatio.
 */
import type { Point } from "./layers";

export interface View {
  scale: number;
  x: number;
  y: number;
}

export const MIN_DEVICE_ZOOM = 0.05;
export const MAX_DEVICE_ZOOM = 32;
export const ZOOM_STEPS = [0.25, 0.5, 1, 2, 4, 8, 16, 32];

export function fitView(imageWidth: number, imageHeight: number, viewWidth: number, viewHeight: number,
                        padding = 12): View {
  const w = Math.max(1, viewWidth - 2 * padding);
  const h = Math.max(1, viewHeight - 2 * padding);
  const scale = Math.min(w / imageWidth, h / imageHeight);
  return { scale, x: (viewWidth - imageWidth * scale) / 2, y: (viewHeight - imageHeight * scale) / 2 };
}

export function clampScale(scale: number, dpr: number): number {
  return Math.min(MAX_DEVICE_ZOOM / dpr, Math.max(MIN_DEVICE_ZOOM / dpr, scale));
}

/** Zoom to a new scale keeping the image point under (sx, sy) fixed on screen. */
export function zoomAbout(view: View, scale: number, sx: number, sy: number): View {
  const ix = (sx - view.x) / view.scale;
  const iy = (sy - view.y) / view.scale;
  return { scale, x: sx - ix * scale, y: sy - iy * scale };
}

export function screenToImage(view: View, sx: number, sy: number): Point {
  return { x: (sx - view.x) / view.scale, y: (sy - view.y) / view.scale };
}

export function imageToScreen(view: View, ix: number, iy: number): Point {
  return { x: ix * view.scale + view.x, y: iy * view.scale + view.y };
}

/** Next fixed zoom step (device zoom) strictly above or below the current one. */
export function stepZoom(deviceZoom: number, direction: 1 | -1): number {
  const epsilon = 1e-6;
  if (direction > 0) return ZOOM_STEPS.find((s) => s > deviceZoom + epsilon) ?? ZOOM_STEPS[ZOOM_STEPS.length - 1];
  for (let i = ZOOM_STEPS.length - 1; i >= 0; i--) if (ZOOM_STEPS[i] < deviceZoom - epsilon) return ZOOM_STEPS[i];
  return ZOOM_STEPS[0];
}

/** Multiplicative zoom factor for a wheel event. */
export function wheelFactor(deltaY: number, deltaMode: number): number {
  const pixels = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY;
  return Math.exp(-Math.max(-400, Math.min(400, pixels)) * 0.002);
}

export function formatZoom(deviceZoom: number): string {
  const percent = deviceZoom * 100;
  return `${percent >= 10 ? Math.round(percent) : percent.toFixed(1)}%`;
}
