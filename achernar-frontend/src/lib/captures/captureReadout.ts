import type { CaptureResult } from "@/api/achernar";
import { formatExposure, TIMES } from "@/lib/format";

export function frameSize(result: Pick<CaptureResult, "width" | "height">): string {
  return `${result.width}${TIMES}${result.height}`;
}

/** The delivered exposure as the camera named it ("1/30 s"), else in seconds. */
export function appliedExposure(meta: CaptureResult["metadata"]): string {
  return meta.shutter && meta.shutter.toLowerCase() !== "bulb" ? formatExposure(meta.shutter) : formatExposure(meta.exposure);
}
