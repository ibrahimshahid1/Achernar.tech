/**
 * Native-resolution label layers and the pixel operations a person draws with.
 *
 * mask:   sky 0, cloud 1, contamination 2, unknown/ignore 255 (local_data ontology)
 * region: 0 outside, 255 inside the independent usable-sky region
 *
 * Nothing here guesses a label: every write comes from a stroke or polygon the
 * reviewer drew. A class label is written only where the region is inside;
 * unknown (255) may be written anywhere.
 */

export const SKY = 0;
export const CLOUD = 1;
export const CONTAMINATION = 2;
export const UNKNOWN = 255;
export const REGION_OUT = 0;
export const REGION_IN = 255;

export type Layer = "mask" | "region";

/** Half-open pixel rectangle [x0, x1) x [y0, y1), already clipped to the image. */
export interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface LabelLayers {
  width: number;
  height: number;
  mask: Uint8Array;
  region: Uint8Array;
}

export interface PaintResult {
  rect: Rect | null;
  written: number;
  /** Class-label pixels refused because they lie outside the region. */
  blocked: number;
}

export function blankLayers(width: number, height: number): LabelLayers {
  return { width, height, mask: new Uint8Array(width * height).fill(UNKNOWN), region: new Uint8Array(width * height) };
}

export function newResult(): PaintResult {
  return { rect: null, written: 0, blocked: 0 };
}

export function unionRect(a: Rect | null, b: Rect | null): Rect | null {
  if (!a) return b;
  if (!b) return a;
  return { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) };
}

export function fullRect(layers: { width: number; height: number }): Rect {
  return { x0: 0, y0: 0, x1: layers.width, y1: layers.height };
}

export function clipRect(rect: Rect, width: number, height: number): Rect | null {
  const x0 = Math.max(0, Math.floor(rect.x0));
  const y0 = Math.max(0, Math.floor(rect.y0));
  const x1 = Math.min(width, Math.ceil(rect.x1));
  const y1 = Math.min(height, Math.ceil(rect.y1));
  return x0 < x1 && y0 < y1 ? { x0, y0, x1, y1 } : null;
}

/** The region rule: a class label needs the region; unknown is allowed everywhere. */
export function maskWriteAllowed(regionValue: number, value: number): boolean {
  return value === UNKNOWN || regionValue !== REGION_OUT;
}

function writePixel(layers: LabelLayers, layer: Layer, value: number, i: number, result: PaintResult): void {
  if (layer === "region") {
    if (layers.region[i] !== value) {
      layers.region[i] = value;
      result.written++;
    }
    return;
  }
  if (layers.mask[i] === value) return;
  if (!maskWriteAllowed(layers.region[i], value)) {
    result.blocked++;
    return;
  }
  layers.mask[i] = value;
  result.written++;
}

/**
 * Stamp a disc of the given diameter (native pixels) centred on (cx, cy).
 * A pixel is inside when its centre is within the radius; the pixel under the
 * centre is always included, so a 1 px brush paints exactly one pixel.
 */
export function stampDisc(layers: LabelLayers, layer: Layer, value: number, cx: number, cy: number,
                          diameter: number, result: PaintResult): void {
  const r = Math.max(0.5, diameter / 2);
  const rect = clipRect({ x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r }, layers.width, layers.height);
  const px = Math.floor(cx);
  const py = Math.floor(cy);
  if (!rect) return;
  const r2 = r * r;
  let touched = false;
  for (let y = rect.y0; y < rect.y1; y++) {
    const dy = y + 0.5 - cy;
    for (let x = rect.x0; x < rect.x1; x++) {
      const dx = x + 0.5 - cx;
      if (dx * dx + dy * dy <= r2 || (x === px && y === py)) {
        writePixel(layers, layer, value, y * layers.width + x, result);
        touched = true;
      }
    }
  }
  if (touched) result.rect = unionRect(result.rect, rect);
}

/** Stamp along a segment, excluding its start (already stamped), without gaps. */
export function paintSegment(layers: LabelLayers, layer: Layer, value: number, from: Point, to: Point,
                             diameter: number, result: PaintResult): void {
  const distance = Math.hypot(to.x - from.x, to.y - from.y);
  const step = Math.max(0.5, diameter / 4);
  const count = Math.max(1, Math.ceil(distance / step));
  for (let i = 1; i <= count; i++) {
    const t = i / count;
    stampDisc(layers, layer, value, from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t, diameter, result);
  }
}

/** Bounding rectangle of a polygon, clipped to the image. */
export function polygonBounds(points: Point[], width: number, height: number): Rect | null {
  if (points.length < 3) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of points) {
    x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y);
    x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y);
  }
  return clipRect({ x0, y0, x1, y1 }, width, height);
}

/**
 * Fill a closed polygon (nonzero winding, so a self-crossing lasso has no
 * holes). A pixel is inside when its centre is.
 */
export function fillPolygon(layers: LabelLayers, layer: Layer, value: number, points: Point[],
                            result: PaintResult): void {
  const bounds = polygonBounds(points, layers.width, layers.height);
  if (!bounds) return;
  const n = points.length;
  const crossings: { x: number; w: number }[] = [];
  for (let y = bounds.y0; y < bounds.y1; y++) {
    const yc = y + 0.5;
    crossings.length = 0;
    for (let i = 0; i < n; i++) {
      const a = points[i];
      const b = points[(i + 1) % n];
      if (a.y <= yc && b.y > yc) crossings.push({ x: a.x + ((yc - a.y) * (b.x - a.x)) / (b.y - a.y), w: 1 });
      else if (b.y <= yc && a.y > yc) crossings.push({ x: a.x + ((yc - a.y) * (b.x - a.x)) / (b.y - a.y), w: -1 });
    }
    if (crossings.length < 2) continue;
    crossings.sort((p, q) => p.x - q.x);
    let winding = 0;
    let start = 0;
    for (const c of crossings) {
      const before = winding;
      winding += c.w;
      if (before === 0 && winding !== 0) start = c.x;
      else if (before !== 0 && winding === 0) {
        const from = Math.max(0, Math.ceil(start - 0.5));
        const to = Math.min(layers.width, Math.ceil(c.x - 0.5));
        for (let x = from; x < to; x++) writePixel(layers, layer, value, y * layers.width + x, result);
        if (from < to) result.rect = unionRect(result.rect, { x0: from, y0: y, x1: to, y1: y + 1 });
      }
    }
  }
}

/** Set every labelled pixel outside the region back to unknown (an explicit reviewer action). */
export function clearOutside(layers: LabelLayers, result: PaintResult): void {
  const { width, mask, region } = layers;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] !== UNKNOWN && region[i] === REGION_OUT) {
      mask[i] = UNKNOWN;
      result.written++;
      const x = i % width;
      const y = (i - x) / width;
      result.rect = unionRect(result.rect, { x0: x, y0: y, x1: x + 1, y1: y + 1 });
    }
  }
}

export interface LayerStats {
  regionPixels: number;
  labelled: number;
  sky: number;
  cloud: number;
  contamination: number;
  /** Labelled pixels outside the region: local_data refuses these. */
  outside: number;
  /** Mask values outside the ontology (should never happen; shown if it does). */
  invalid: number;
}

export function layerStats(layers: LabelLayers): LayerStats {
  const { mask, region } = layers;
  const stats: LayerStats = { regionPixels: 0, labelled: 0, sky: 0, cloud: 0, contamination: 0, outside: 0, invalid: 0 };
  for (let i = 0; i < mask.length; i++) {
    const inside = region[i] !== REGION_OUT;
    if (inside) stats.regionPixels++;
    const m = mask[i];
    if (m === UNKNOWN) continue;
    stats.labelled++;
    if (!inside) stats.outside++;
    if (m === SKY) stats.sky++;
    else if (m === CLOUD) stats.cloud++;
    else if (m === CONTAMINATION) stats.contamination++;
    else stats.invalid++;
  }
  return stats;
}

/** First index whose value is outside the allowed set, or -1. */
export function firstInvalid(values: Uint8Array, allowed: readonly number[]): number {
  const ok = new Uint8Array(256);
  for (const v of allowed) ok[v] = 1;
  for (let i = 0; i < values.length; i++) if (!ok[values[i]]) return i;
  return -1;
}

export const MASK_VALUES = [SKY, CLOUD, CONTAMINATION, UNKNOWN] as const;
export const REGION_VALUES = [REGION_OUT, 1, REGION_IN] as const;
