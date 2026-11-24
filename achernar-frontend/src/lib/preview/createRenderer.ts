/*
 * Renderer selection (redesign plan 6.1.2): WebGL2 first, Canvas2D when
 * WebGL2 is unavailable. A canvas that already holds a WebGL context cannot
 * give a 2D one, so a failure after the WebGL context was created asks the
 * caller for a fresh canvas instead.
 */

import { createCanvas2DRenderer } from "./canvas2dRenderer";
import type { ImageRenderer, RendererKind, RendererOptions } from "./renderer";
import { createWebGL2Renderer } from "./webgl2Renderer";

export type RendererResult =
  | { renderer: ImageRenderer }
  /** Mount a new canvas and ask for `kind`. */
  | { renderer: null; retryWith: RendererKind | null };

export interface RendererFactories {
  webgl2: (canvas: HTMLCanvasElement, options: RendererOptions) => ImageRenderer | null;
  canvas2d: (canvas: HTMLCanvasElement) => ImageRenderer | null;
}

const DEFAULT_FACTORIES: RendererFactories = { webgl2: createWebGL2Renderer, canvas2d: createCanvas2DRenderer };

/**
 * Whether the WebGL2 attempt left a context on the canvas. Called only after
 * that attempt: getContext("webgl2") then returns the context it created, or
 * null again when WebGL2 is unavailable, so it never creates one here.
 */
function boundToWebGL(canvas: HTMLCanvasElement): boolean {
  try {
    return canvas.getContext("webgl2") !== null;
  } catch {
    return false;
  }
}

export function createRenderer(
  canvas: HTMLCanvasElement,
  kind: RendererKind,
  options: RendererOptions = {},
  factories: RendererFactories = DEFAULT_FACTORIES,
): RendererResult {
  if (kind === "webgl2") {
    const webgl = factories.webgl2(canvas, options);
    if (webgl) return { renderer: webgl };
    if (boundToWebGL(canvas)) return { renderer: null, retryWith: "canvas2d" };
  }
  const flat = factories.canvas2d(canvas);
  return flat ? { renderer: flat } : { renderer: null, retryWith: null };
}
