/*
 * The Canvas2D fallback renderer (redesign plan 6.1.2): draws only. No
 * stretch and no Night mapping of its own; its canvas carries no data-night,
 * so the #night-luma filter makes it red-only in Night (plan 3.4).
 */

import type { DrawParams, FrameSource, ImageRenderer } from "./renderer";

type Surface = HTMLCanvasElement | OffscreenCanvas;
type Surface2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

function makeSurface(width: number, height: number): Surface | null {
  if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(width, height);
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/** A Canvas2D renderer on `canvas`, or null when it has no 2D context. */
export function createCanvas2DRenderer(canvas: HTMLCanvasElement): ImageRenderer | null {
  let ctx: CanvasRenderingContext2D | null;
  try {
    ctx = canvas.getContext("2d", { alpha: false });
  } catch {
    ctx = null;
  }
  if (!ctx) return null;
  const view = ctx;
  let source: Surface | null = null;
  let sourceCtx: Surface2D | null = null;
  let has = false;

  return {
    kind: "canvas2d",
    supportsStretch: false,
    upload(frame: FrameSource, width: number, height: number) {
      if (!source || source.width !== width || source.height !== height) {
        source = makeSurface(width, height);
        sourceCtx = (source?.getContext("2d") as Surface2D | null | undefined) ?? null;
      }
      if (!sourceCtx) return;
      sourceCtx.drawImage(frame, 0, 0, width, height);
      has = true;
    },
    clear() {
      has = false;
    },
    resize(width: number, height: number) {
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
    },
    draw(params: DrawParams) {
      view.setTransform(1, 0, 0, 1, 0, 0);
      view.fillStyle = params.background || "#000000";
      view.fillRect(0, 0, canvas.width, canvas.height);
      if (!has || !source) return;
      view.imageSmoothingEnabled = !params.nearest;
      view.setTransform(params.scale, 0, 0, params.scale, params.offsetX, params.offsetY);
      view.drawImage(source, 0, 0);
      view.setTransform(1, 0, 0, 1, 0, 0);
    },
    readPixel(x: number, y: number) {
      if (!has || !source || !sourceCtx) return null;
      const ix = Math.floor(x);
      const iy = Math.floor(y);
      if (ix < 0 || iy < 0 || ix >= source.width || iy >= source.height) return null;
      const data = sourceCtx.getImageData(ix, iy, 1, 1).data;
      return [data[0], data[1], data[2]];
    },
    hasFrame: () => has,
    dispose() {
      source = null;
      sourceCtx = null;
    },
  };
}
