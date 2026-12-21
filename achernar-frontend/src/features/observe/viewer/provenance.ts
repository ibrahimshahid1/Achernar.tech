/*
 * The provenance chip's text (plan 6.1.2 HUD, 7.2 ProvenanceChip). Always on
 * the image: where the frame came from, its encoding and size, the fresh
 * frame rate, the display stretch, the daemon's own live stretch when the
 * camera exposes it (to stop double stretching), and SIMULATOR for `sim`.
 */

import type { CamParam } from "@/api/achernar";
import { NO_DATA } from "@/lib/format";
import type { PreviewTransport } from "@/lib/preview/previewService";
import type { RendererKind } from "@/lib/preview/renderer";
import type { StretchMode } from "@/lib/preview/stretch";

export const BASIC_RENDERER = "Basic renderer: stretch unavailable";

export interface ProvenanceInput {
  transport: PreviewTransport | null;
  /** "JPEG". */
  encoding: string | null;
  mono16?: boolean;
  width: number | null;
  height: number | null;
  /** Fresh frames per second (not deliveries). */
  fps: number | null;
  /** Frames handed to the renderer per second. */
  displayedFps: number | null;
  stretch: StretchMode;
  renderer: RendererKind | null;
  /** The daemon's `live_stretch` control, when readable; null when absent. */
  liveStretch: boolean | null;
  simulated: boolean;
}

const SOURCE_LABEL: Record<PreviewTransport, string> = {
  socket: "LIVE VIEW",
  relay: "RELAY SNAPSHOT ~1.3 Hz",
  snapshot: "SNAPSHOT ~1.3 Hz",
};

function fpsText(fps: number | null, displayed: number | null): string {
  if (fps === null || !Number.isFinite(fps)) return `${NO_DATA} fps`;
  // The low-end budget (plan 9.5): say so when the display falls behind.
  if (displayed !== null && fps >= 2 && displayed < fps * 0.9) {
    return `displaying ${Math.round(displayed)} of ${Math.round(fps)} fps`;
  }
  return `${fps.toFixed(1)} fps`;
}

export function provenanceSegments(input: ProvenanceInput): string[] {
  const segments = [input.transport ? SOURCE_LABEL[input.transport] : "PREVIEW"];
  segments.push(input.mono16 ? "Mono16 → asinh JPEG 8-bit" : `camera ${input.encoding ?? "JPEG"} 8-bit`);
  segments.push(input.width && input.height ? `${input.width}×${input.height}` : `${NO_DATA}×${NO_DATA}`);
  segments.push(fpsText(input.fps, input.displayedFps));
  if (input.renderer === "canvas2d") segments.push(BASIC_RENDERER);
  else segments.push(`stretch: ${input.stretch === "boost" ? "Boost (display only)" : input.stretch === "manual" ? "Manual" : "Off"}`);
  if (input.liveStretch !== null) segments.push(`daemon live stretch: ${input.liveStretch ? "on" : "off"}`);
  if (input.simulated) segments.push("SIMULATOR");
  return segments;
}

export function provenanceText(input: ProvenanceInput): string {
  return provenanceSegments(input).join(" · ");
}

/** The daemon's live-stretch flag, when the camera has a readable `live_stretch` control. */
export function liveStretchOf(controls: readonly CamParam[] | null | undefined): boolean | null {
  const control = controls?.find((c) => c.name === "live_stretch");
  if (!control || !Number.isFinite(control.current)) return null;
  return control.current !== 0;
}

/** Focus mode's provenance (plan 6.1.9): "Preview JPEG 960×640 · display-referred · not measured". */
export function focusProvenance(encoding: string | null, width: number | null, height: number | null, measured = false): string {
  const size = width && height ? ` ${width}×${height}` : "";
  return `Preview ${encoding ?? "JPEG"}${size} · display-referred · ${measured ? "measurements from sensor stream" : "not measured"}`;
}

/** The download name: achernar-preview-<UTC>.jpg, e.g. achernar-preview-20261124T051230Z.jpg. */
export function previewFileName(epochMs: number, mimeType: string = "image/jpeg"): string {
  const d = new Date(Number.isFinite(epochMs) ? epochMs : Date.now());
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp = `${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}T${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}${pad(d.getUTCSeconds())}Z`;
  const ext = mimeType === "image/png" ? "png" : "jpg";
  return `achernar-preview-${stamp}.${ext}`;
}
