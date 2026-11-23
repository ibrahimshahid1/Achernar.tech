/** Tool state, what each paint writes, when painting is blocked, and keyboard commands. */
import { CLOUD, CONTAMINATION, REGION_IN, REGION_OUT, SKY, UNKNOWN, type Layer } from "./layers";

export type Tool = "brush" | "polygon" | "lasso" | "pan";
export type Paint = "region-in" | "region-out" | "sky" | "cloud" | "contamination" | "unknown";

export interface ToolState {
  tool: Tool;
  paint: Paint;
  /** Brush diameter in native image pixels. */
  brushSize: number;
  /** Overlay opacity, 0..1. */
  opacity: number;
}

export const BRUSH_MIN = 1;
export const BRUSH_MAX = 400;

export const INITIAL_TOOLS: ToolState = { tool: "brush", paint: "region-in", brushSize: 32, opacity: 0.6 };

export interface PaintInfo {
  id: Paint;
  label: string;
  key: string;
  layer: Layer;
  value: number;
}

export const REGION_PAINTS: PaintInfo[] = [
  { id: "region-in", label: "Add to region", key: "R", layer: "region", value: REGION_IN },
  { id: "region-out", label: "Remove from region", key: "O", layer: "region", value: REGION_OUT },
];

export const LABEL_PAINTS: PaintInfo[] = [
  { id: "sky", label: "Sky", key: "S", layer: "mask", value: SKY },
  { id: "cloud", label: "Cloud", key: "C", layer: "mask", value: CLOUD },
  { id: "contamination", label: "Contamination", key: "X", layer: "mask", value: CONTAMINATION },
  { id: "unknown", label: "Unknown (eraser)", key: "U", layer: "mask", value: UNKNOWN },
];

export const TOOLS: { id: Tool; label: string; key: string }[] = [
  { id: "brush", label: "Brush", key: "B" },
  { id: "polygon", label: "Polygon", key: "P" },
  { id: "lasso", label: "Lasso", key: "L" },
  { id: "pan", label: "Pan", key: "H" },
];

const PAINT_INFO = new Map([...REGION_PAINTS, ...LABEL_PAINTS].map((p) => [p.id, p]));

export function paintInfo(paint: Paint): PaintInfo {
  return PAINT_INFO.get(paint)!;
}

export type ToolAction =
  | { type: "tool"; tool: Tool }
  | { type: "paint"; paint: Paint }
  | { type: "brushSize"; size: number }
  | { type: "brushStep"; direction: 1 | -1 }
  | { type: "opacity"; value: number };

export function clampBrush(size: number): number {
  if (!Number.isFinite(size)) return BRUSH_MIN;
  return Math.min(BRUSH_MAX, Math.max(BRUSH_MIN, Math.round(size)));
}

export function stepBrush(size: number, direction: 1 | -1): number {
  const scaled = direction > 0 ? Math.max(size + 1, size * 1.25) : Math.min(size - 1, size / 1.25);
  return clampBrush(scaled);
}

export function toolReducer(state: ToolState, action: ToolAction): ToolState {
  switch (action.type) {
    case "tool":
      return state.tool === action.tool ? state : { ...state, tool: action.tool };
    case "paint": {
      // Choosing what to paint while panning returns to the brush.
      const tool = state.tool === "pan" ? "brush" : state.tool;
      return { ...state, paint: action.paint, tool };
    }
    case "brushSize":
      return { ...state, brushSize: clampBrush(action.size) };
    case "brushStep":
      return { ...state, brushSize: stepBrush(state.brushSize, action.direction) };
    case "opacity":
      return { ...state, opacity: Math.min(1, Math.max(0, Number.isFinite(action.value) ? action.value : state.opacity)) };
  }
}

export interface PaintContext {
  loaded: boolean;
  sealed: boolean;
  regionPixels: number;
}

/** Why painting with this paint is not possible now, or null when it is. */
export function paintBlockReason(paint: Paint, context: PaintContext): string | null {
  if (!context.loaded) return "No sample is open.";
  if (context.sealed) return "This sample is sealed and read-only.";
  const info = paintInfo(paint);
  if (info.layer === "mask" && info.value !== UNKNOWN && context.regionPixels === 0) {
    return "Draw the usable-sky region first. Class labels can only go inside it.";
  }
  return null;
}

export type Command =
  | ToolAction
  | { type: "undo" }
  | { type: "redo" }
  | { type: "save" }
  | { type: "fit" }
  | { type: "actual" }
  | { type: "zoom"; direction: 1 | -1 }
  | { type: "polygonClose" }
  | { type: "polygonCancel" }
  | { type: "polygonBack" };

export interface KeyInput {
  key: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
  altKey?: boolean;
}

/** Map a keydown to a command. Shown on the buttons as visible text. */
export function keyCommand(event: KeyInput): Command | null {
  const key = event.key;
  const mod = !!(event.ctrlKey || event.metaKey);
  if (event.altKey) return null;
  if (mod) {
    const lower = key.toLowerCase();
    if (lower === "z") return event.shiftKey ? { type: "redo" } : { type: "undo" };
    if (lower === "y") return { type: "redo" };
    if (lower === "s") return { type: "save" };
    return null;
  }
  switch (key) {
    case "Enter": return { type: "polygonClose" };
    case "Escape": return { type: "polygonCancel" };
    case "Backspace": return { type: "polygonBack" };
    case "[": return { type: "brushStep", direction: -1 };
    case "]": return { type: "brushStep", direction: 1 };
    case "f": case "F": return { type: "fit" };
    case "1": return { type: "actual" };
    case "+": case "=": return { type: "zoom", direction: 1 };
    case "-": case "_": case "−": return { type: "zoom", direction: -1 };
  }
  const upper = key.length === 1 ? key.toUpperCase() : "";
  const tool = TOOLS.find((t) => t.key === upper);
  if (tool) return { type: "tool", tool: tool.id };
  const paint = [...REGION_PAINTS, ...LABEL_PAINTS].find((p) => p.key === upper);
  if (paint) return { type: "paint", paint: paint.id };
  return null;
}

/** Brush slider position 0..100 on a log scale, so small brushes stay precise. */
export function brushToSlider(size: number): number {
  return Math.round((100 * Math.log(clampBrush(size) / BRUSH_MIN)) / Math.log(BRUSH_MAX / BRUSH_MIN));
}

export function sliderToBrush(position: number): number {
  return clampBrush(BRUSH_MIN * Math.pow(BRUSH_MAX / BRUSH_MIN, Math.min(100, Math.max(0, position)) / 100));
}
