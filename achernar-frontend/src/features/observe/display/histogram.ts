import { SAMPLE_STEP } from "@/lib/preview/stretch";
import type { DisplayedFrame } from "../viewer/engine";

export const channels = ["Luma", "R", "G", "B"] as const;
export type Channel = (typeof channels)[number];

export function histogram(data: Uint8ClampedArray) {
  const bins = {
    Luma: new Uint32Array(256),
    R: new Uint32Array(256),
    G: new Uint32Array(256),
    B: new Uint32Array(256),
  };
  for (let i = 0; i + 3 < data.length; i += 4) {
    const r = data[i],
      g = data[i + 1],
      b = data[i + 2];
    bins.R[r]++;
    bins.G[g]++;
    bins.B[b]++;
    bins.Luma[Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b)]++;
  }
  return { bins, count: Math.floor(data.length / 4) };
}

export type Histogram = ReturnType<typeof histogram>;

// The viewer owns its original bytes. Never transfer or detach the Save buffer.
// Read the complete preview before stretch, pan, zoom and Night recolouring.
export async function sampleFrame(frame: DisplayedFrame, surface: HTMLCanvasElement | OffscreenCanvas) {
  const image = await createImageBitmap(new Blob([frame.bytes], { type: frame.mimeType }));
  try {
    const w = (surface.width = Math.max(1, Math.floor(image.width / SAMPLE_STEP)));
    const h = (surface.height = Math.max(1, Math.floor(image.height / SAMPLE_STEP)));
    const ctx = surface.getContext("2d", { willReadFrequently: true }) as
      CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
    if (!ctx) throw new Error("Missing 2D context");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(image, 0, 0, w, h);
    return histogram(ctx.getImageData(0, 0, w, h).data);
  } finally {
    image.close();
  }
}
