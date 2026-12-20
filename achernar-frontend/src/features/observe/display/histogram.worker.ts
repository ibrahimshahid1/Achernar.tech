import { sampleFrame } from "./histogram";
import type { DisplayedFrame } from "../viewer/engine";

const surface = new OffscreenCanvas(1, 1);
self.onmessage = async ({ data }: MessageEvent<DisplayedFrame>) => {
  try {
    self.postMessage(await sampleFrame(data, surface));
  } catch {
    self.postMessage(null);
  }
};
