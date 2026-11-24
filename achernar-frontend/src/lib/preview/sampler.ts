/*
 * The 1:6 sample Boost's statistics come from (redesign plan 6.1.2). The
 * frame is drawn into a surface one sixth of its size with smoothing off, so
 * each sampled value is one source pixel (nearest neighbour), then read once.
 * Called at most once a second, so its cost stays out of the per-frame budget.
 */

import type { FrameSource } from "./renderer";
import { SAMPLE_STEP, sampleStats, type SampleStats } from "./stretch";

type Surface = HTMLCanvasElement | OffscreenCanvas;
type Surface2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export interface FrameSampler {
  sample(frame: FrameSource, width: number, height: number): SampleStats | null;
}

export function createFrameSampler(step: number = SAMPLE_STEP): FrameSampler {
  let surface: Surface | null = null;
  let ctx: Surface2D | null = null;
  return {
    sample(frame, width, height) {
      const w = Math.max(1, Math.floor(width / step));
      const h = Math.max(1, Math.floor(height / step));
      try {
        if (!surface || surface.width !== w || surface.height !== h) {
          if (typeof OffscreenCanvas !== "undefined") surface = new OffscreenCanvas(w, h);
          else if (typeof document !== "undefined") {
            surface = document.createElement("canvas");
            surface.width = w;
            surface.height = h;
          } else return null;
          ctx = (surface.getContext("2d", { willReadFrequently: true }) as Surface2D | null) ?? null;
        }
        if (!ctx) return null;
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(frame, 0, 0, w, h);
        return sampleStats(ctx.getImageData(0, 0, w, h).data, w, h, 1);
      } catch {
        return null;
      }
    },
  };
}
