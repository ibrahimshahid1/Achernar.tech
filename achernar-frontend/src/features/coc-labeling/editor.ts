/**
 * The in-memory label editor for one sample: layers, strokes, undo and redo,
 * and saved/unsaved tracking. No DOM; the canvas listens for changed pixels and
 * React listens for committed steps.
 */
import {
  clearOutside, clipRect, fillPolygon, layerStats, newResult, paintSegment, polygonBounds, stampDisc, unionRect,
  type Layer, type LabelLayers, type LayerStats, type PaintResult, type Point, type Rect,
} from "./layers";

export interface Patch {
  layer: Layer;
  rect: Rect;
  before: Uint8Array;
  after: Uint8Array;
}

export interface Step {
  id: number;
  label: string;
  patches: Patch[];
}

export interface EditOutcome {
  /** True when a pixel changed and an undo step was recorded. */
  changed: boolean;
  /** Class-label pixels refused because they lie outside the region. */
  blocked: number;
}

export function copyRect(buffer: Uint8Array, width: number, rect: Rect): Uint8Array {
  const w = rect.x1 - rect.x0;
  const out = new Uint8Array(w * (rect.y1 - rect.y0));
  for (let y = rect.y0; y < rect.y1; y++) {
    out.set(buffer.subarray(y * width + rect.x0, y * width + rect.x1), (y - rect.y0) * w);
  }
  return out;
}

export function pasteRect(buffer: Uint8Array, width: number, rect: Rect, data: Uint8Array): void {
  const w = rect.x1 - rect.x0;
  for (let y = rect.y0; y < rect.y1; y++) {
    buffer.set(data.subarray((y - rect.y0) * w, (y - rect.y0 + 1) * w), y * width + rect.x0);
  }
}

function stepBytes(step: Step): number {
  return step.patches.reduce((sum, p) => sum + p.before.length + p.after.length, 0);
}

interface Stroke {
  layer: Layer;
  value: number;
  label: string;
  snapshot: Uint8Array;
  result: PaintResult;
  last: Point;
  diameter: number;
}

export const DEFAULT_HISTORY_BYTES = 192 * 1024 * 1024;
export const DEFAULT_HISTORY_STEPS = 200;

export class LabelEditor {
  readonly width: number;
  readonly height: number;
  readonly layers: LabelLayers;
  private readonly limitBytes: number;
  private readonly limitSteps: number;
  private past: Step[] = [];
  private future: Step[] = [];
  private bytes = 0;
  private nextId = 1;
  private baseId = 0;
  private savedId = 0;
  private version = 0;
  private stroke: Stroke | null = null;
  private statsCache: { version: number; stats: LayerStats } | null = null;
  private readonly listeners = new Set<() => void>();
  private readonly pixelListeners = new Set<(rect: Rect) => void>();

  constructor(width: number, height: number, mask: Uint8Array, region: Uint8Array,
              limits: { bytes?: number; steps?: number } = {}) {
    if (mask.length !== width * height || region.length !== width * height) {
      throw new Error(`Layer size does not match ${width}x${height}`);
    }
    this.width = width;
    this.height = height;
    this.layers = { width, height, mask, region };
    this.limitBytes = limits.bytes ?? DEFAULT_HISTORY_BYTES;
    this.limitSteps = limits.steps ?? DEFAULT_HISTORY_STEPS;
  }

  // -- subscriptions (arrow properties so React can pass them directly) -----
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getVersion = (): number => this.version;

  onPixels(listener: (rect: Rect) => void): () => void {
    this.pixelListeners.add(listener);
    return () => this.pixelListeners.delete(listener);
  }

  private emitPixels(rect: Rect | null): void {
    if (rect) for (const listener of this.pixelListeners) listener(rect);
  }

  private commit(): void {
    this.version++;
    for (const listener of this.listeners) listener();
  }

  // -- derived state ---------------------------------------------------------
  stats(): LayerStats {
    if (this.statsCache?.version !== this.version) {
      this.statsCache = { version: this.version, stats: layerStats(this.layers) };
    }
    return this.statsCache.stats;
  }

  get canUndo(): boolean {
    return this.past.length > 0 && !this.stroke;
  }

  get canRedo(): boolean {
    return this.future.length > 0 && !this.stroke;
  }

  get isStroking(): boolean {
    return this.stroke !== null;
  }

  /** Identity of the current state, for marking a save made from a snapshot. */
  get stateId(): number {
    return this.past.length ? this.past[this.past.length - 1].id : this.baseId;
  }

  get isDirty(): boolean {
    return this.stateId !== this.savedId || this.stroke !== null;
  }

  markSaved(stateId: number = this.stateId): void {
    this.savedId = stateId;
    this.commit();
  }

  buffer(layer: Layer): Uint8Array {
    return layer === "mask" ? this.layers.mask : this.layers.region;
  }

  // -- edits -----------------------------------------------------------------
  beginStroke(layer: Layer, value: number, at: Point, diameter: number, label: string): void {
    if (this.stroke) this.endStroke();
    const result = newResult();
    this.stroke = { layer, value, label, snapshot: this.buffer(layer).slice(), result, last: at, diameter };
    stampDisc(this.layers, layer, value, at.x, at.y, diameter, result);
    this.emitPixels(result.rect);
  }

  extendStroke(to: Point): void {
    const stroke = this.stroke;
    if (!stroke) return;
    const segment = newResult();
    paintSegment(this.layers, stroke.layer, stroke.value, stroke.last, to, stroke.diameter, segment);
    stroke.last = to;
    stroke.result.written += segment.written;
    stroke.result.blocked += segment.blocked;
    stroke.result.rect = unionRect(stroke.result.rect, segment.rect);
    this.emitPixels(segment.rect);
  }

  endStroke(): EditOutcome {
    const stroke = this.stroke;
    if (!stroke) return { changed: false, blocked: 0 };
    this.stroke = null;
    const { rect, written, blocked } = stroke.result;
    if (rect && written > 0) {
      const buffer = this.buffer(stroke.layer);
      this.push({ label: stroke.label, patches: [{ layer: stroke.layer, rect,
        before: copyRect(stroke.snapshot, this.width, rect), after: copyRect(buffer, this.width, rect) }] });
    } else {
      this.commit();
    }
    return { changed: !!rect && written > 0, blocked };
  }

  cancelStroke(): void {
    const stroke = this.stroke;
    if (!stroke) return;
    this.stroke = null;
    const rect = stroke.result.rect;
    if (rect) {
      pasteRect(this.buffer(stroke.layer), this.width, rect, copyRect(stroke.snapshot, this.width, rect));
      this.emitPixels(rect);
    }
    this.commit();
  }

  polygon(layer: Layer, value: number, points: Point[], label: string): EditOutcome {
    const bounds = polygonBounds(points, this.width, this.height);
    if (!bounds || this.stroke) return { changed: false, blocked: 0 };
    return this.apply(layer, bounds, label, (result) => fillPolygon(this.layers, layer, value, points, result));
  }

  clearOutside(): EditOutcome {
    const rect = clipRect({ x0: 0, y0: 0, x1: this.width, y1: this.height }, this.width, this.height);
    if (!rect || this.stroke) return { changed: false, blocked: 0 };
    return this.apply("mask", rect, "Set labels outside the region to unknown",
      (result) => clearOutside(this.layers, result));
  }

  private apply(layer: Layer, bounds: Rect, label: string, edit: (result: PaintResult) => void): EditOutcome {
    const buffer = this.buffer(layer);
    const before = copyRect(buffer, this.width, bounds);
    const result = newResult();
    edit(result);
    if (!result.rect || result.written === 0) return { changed: false, blocked: result.blocked };
    this.push({ label, patches: [{ layer, rect: bounds, before, after: copyRect(buffer, this.width, bounds) }] });
    this.emitPixels(bounds);
    return { changed: true, blocked: result.blocked };
  }

  private push(step: Omit<Step, "id">): void {
    const full: Step = { ...step, id: this.nextId++ };
    for (const dropped of this.future) this.bytes -= stepBytes(dropped);
    this.future = [];
    this.past.push(full);
    this.bytes += stepBytes(full);
    while (this.past.length > 1 && (this.bytes > this.limitBytes || this.past.length > this.limitSteps)) {
      const evicted = this.past.shift()!;
      this.bytes -= stepBytes(evicted);
      this.baseId = evicted.id;
    }
    this.commit();
  }

  undo(): Step | null {
    if (!this.canUndo) return null;
    const step = this.past.pop()!;
    for (const patch of [...step.patches].reverse()) {
      pasteRect(this.buffer(patch.layer), this.width, patch.rect, patch.before);
      this.emitPixels(patch.rect);
    }
    this.future.push(step);
    this.commit();
    return step;
  }

  redo(): Step | null {
    if (!this.canRedo) return null;
    const step = this.future.pop()!;
    for (const patch of step.patches) {
      pasteRect(this.buffer(patch.layer), this.width, patch.rect, patch.after);
      this.emitPixels(patch.rect);
    }
    this.past.push(step);
    this.commit();
    return step;
  }

  /** Byte copies of both layers, taken synchronously for an upload. */
  snapshot(): { stateId: number; mask: Uint8Array; region: Uint8Array } {
    return { stateId: this.stateId, mask: this.layers.mask.slice(), region: this.layers.region.slice() };
  }

  get historyDepth(): { undo: number; redo: number; bytes: number } {
    return { undo: this.past.length, redo: this.future.length, bytes: this.bytes };
  }
}
