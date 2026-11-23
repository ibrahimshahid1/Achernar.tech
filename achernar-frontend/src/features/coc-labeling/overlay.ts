/**
 * Colour the human label layers for display. Only the reviewer's own mask and
 * region are ever drawn here; there is no model or prior-label input.
 */
import { CLOUD, CONTAMINATION, REGION_OUT, SKY, UNKNOWN, type LabelLayers, type Rect } from "./layers";

export type RGB = readonly [number, number, number];

export interface OverlayPalette {
  sky: RGB;
  cloud: RGB;
  contamination: RGB;
  /** Dims pixels outside the usable-sky region. */
  outside: RGB;
  /** Labelled pixels outside the region (refused on save). */
  violation: RGB;
  /** Cursor and polygon strokes over the image well. */
  ink: RGB;
  well: RGB;
}

/** Overlay alpha before the opacity control is applied. */
export const OUTSIDE_ALPHA = 180;
export const LABEL_ALPHA = 255;

/** Design tokens each overlay colour comes from (src/styles/tokens.css). */
export const PALETTE_TOKENS: Record<keyof OverlayPalette, string> = {
  sky: "--ac-viz-1",
  cloud: "--ac-viz-2",
  contamination: "--ac-viz-3",
  outside: "--ac-viewport",
  violation: "--ac-status-critical",
  ink: "--ac-well-fg",
  well: "--ac-viewport",
};

const NEUTRAL: RGB = [128, 128, 128];

/** Parse #rgb, #rrggbb, rgb(r g b) and rgb(r, g, b) colours. */
export function parseCssColor(value: string): RGB | null {
  const text = value.trim();
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(text);
  if (hex) {
    const h = hex[1].length === 3 ? hex[1].replace(/./g, (c) => c + c) : hex[1];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const rgb = /^rgba?\(\s*(\d+(?:\.\d+)?)[\s,]+(\d+(?:\.\d+)?)[\s,]+(\d+(?:\.\d+)?)/i.exec(text);
  if (!rgb) return null;
  const [r, g, b] = [rgb[1], rgb[2], rgb[3]].map((v) => Math.min(255, Math.round(Number(v))));
  return [r, g, b];
}

/** Read the overlay palette from the current theme's tokens. */
export function readPalette(element: Element): OverlayPalette {
  const style = getComputedStyle(element);
  const entries = Object.entries(PALETTE_TOKENS).map(([name, token]) =>
    [name, parseCssColor(style.getPropertyValue(token)) ?? NEUTRAL]);
  return Object.fromEntries(entries) as OverlayPalette;
}

export function cssColor(rgb: RGB, alpha = 1): string {
  return `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]} / ${alpha})`;
}

/**
 * Write RGBA overlay pixels for `rect` into `out`, an RGBA buffer laid out at
 * `outWidth` pixels per row (the full image width for a full-size ImageData).
 */
export function composeOverlay(layers: LabelLayers, palette: OverlayPalette, rect: Rect,
                               out: Uint8ClampedArray, outWidth = layers.width): void {
  const { width, mask, region } = layers;
  for (let y = rect.y0; y < rect.y1; y++) {
    for (let x = rect.x0; x < rect.x1; x++) {
      const i = y * width + x;
      const o = (y * outWidth + x) * 4;
      const m = mask[i];
      let color: RGB | null;
      let alpha = LABEL_ALPHA;
      if (region[i] === REGION_OUT) {
        if (m === UNKNOWN) {
          color = palette.outside;
          alpha = OUTSIDE_ALPHA;
        } else {
          color = palette.violation;
        }
      } else if (m === UNKNOWN) {
        color = null;
      } else if (m === SKY) {
        color = palette.sky;
      } else if (m === CLOUD) {
        color = palette.cloud;
      } else if (m === CONTAMINATION) {
        color = palette.contamination;
      } else {
        color = palette.violation;
      }
      if (color) {
        out[o] = color[0];
        out[o + 1] = color[1];
        out[o + 2] = color[2];
        out[o + 3] = alpha;
      } else {
        out[o] = 0;
        out[o + 1] = 0;
        out[o + 2] = 0;
        out[o + 3] = 0;
      }
    }
  }
}
