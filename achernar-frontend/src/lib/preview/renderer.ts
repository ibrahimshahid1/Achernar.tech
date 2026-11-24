/*
 * The viewport's renderers (redesign plan 6.1.2 "Renderers", 3.4).
 *
 * Both sit behind `ImageRenderer`:
 * - WebGL2 (primary): one texture, one quad, a view transform; uniforms for
 *   the stretch and for Night, where it outputs (L, 0, 0) with
 *   L = 0.2126 R + 0.7152 G + 0.0722 B. Its canvas carries data-night="shader".
 * - Canvas2D (fallback when WebGL2 is unavailable or its context is lost):
 *   draws only, so stretch is unavailable. Its canvas has no data-night, so in
 *   Night the #night-luma filter makes it red-only.
 *
 * `upload` copies the frame synchronously, so the caller may close the
 * ImageBitmap right after it.
 */

import type { StretchParams } from "./stretch";

export type RendererKind = "webgl2" | "canvas2d";

/** What a renderer can draw from: an ImageBitmap, a canvas, an image. */
export type FrameSource = CanvasImageSource & { readonly width: number; readonly height: number };

export interface DrawParams {
  /** Image px → backing-store px: device = image × scale + offset. */
  scale: number;
  offsetX: number;
  offsetY: number;
  /** The well colour (`--ac-viewport`) as #rrggbb. */
  background: string;
  /** Nearest-neighbour sampling (100% and above). */
  nearest: boolean;
  /** WebGL2 only; ignored by Canvas2D. */
  stretch: StretchParams | null;
  /** WebGL2 only: output (L, 0, 0). Canvas2D relies on the CSS filter. */
  night: boolean;
}

export interface ImageRenderer {
  readonly kind: RendererKind;
  readonly supportsStretch: boolean;
  /** Copy the frame in. Synchronous: the source may be closed afterwards. */
  upload(source: FrameSource, width: number, height: number): void;
  /** Drop the frame; the next draw shows the well colour only. */
  clear(): void;
  /** The backing store, in device px. */
  resize(width: number, height: number): void;
  draw(params: DrawParams): void;
  /** The displayed frame's 8-bit RGB at an image pixel, or null. Display values, never ADU. */
  readPixel(x: number, y: number): [number, number, number] | null;
  hasFrame(): boolean;
  dispose(): void;
}

export interface RendererOptions {
  /** WebGL2: the context was lost; switch to Canvas2D. */
  onContextLost?: () => void;
}

/** `#rgb` or `#rrggbb` → 0..1 floats; black for anything else (tokens ship as hex, plan 3.13). */
export function parseHexColour(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return [0, 0, 0];
  const h = m[1].length === 3 ? m[1].split("").map((c) => c + c).join("") : m[1];
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as [number, number, number];
}
