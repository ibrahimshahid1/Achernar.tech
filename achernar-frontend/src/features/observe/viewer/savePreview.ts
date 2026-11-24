/*
 * Save preview JPEG (plan 6.1.2): the displayed frame's original bytes, true
 * colour whatever the theme, as achernar-preview-<UTC>.jpg. It is an 8-bit
 * preview, not a science frame, and the toolbar says so.
 */

import type { DisplayedFrame } from "./engine";
import { previewFileName } from "./provenance";

export const SAVE_PREVIEW_NOTE = "8-bit preview, not a science frame";

export function downloadFrame(frame: DisplayedFrame, doc: Document = document): string {
  const name = previewFileName(frame.timestampMs ?? frame.receivedAt, frame.mimeType);
  const url = URL.createObjectURL(new Blob([frame.bytes], { type: frame.mimeType }));
  const link = doc.createElement("a");
  link.href = url;
  link.download = name;
  link.rel = "noopener";
  doc.body.appendChild(link);
  link.click();
  link.remove();
  // Revoked after the browser has started the download.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return name;
}

export function savePreview(engine: { displayedFrame(): DisplayedFrame | null }): boolean {
  const frame = engine.displayedFrame();
  if (!frame) return false;
  downloadFrame(frame);
  return true;
}
