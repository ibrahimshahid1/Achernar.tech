/*
 * React access to the preview service (plan 6.1.2). Subscribing is an effect;
 * frames reach the handlers outside React (never React state per frame), and
 * the rate can change without resubscribing.
 */

import { useEffect, useEffectEvent, useRef } from "react";
import { previewService, type PreviewFrame, type PreviewService, type PreviewSubscription } from "./previewService";

export interface PreviewHandlers {
  onFrame?(frame: PreviewFrame): void;
  onClear?(): void;
}

/** Keep the stream open at `rateHz` while mounted; `rateHz` of 0 does not subscribe. */
export function usePreviewStream(rateHz: number, handlers: PreviewHandlers = {}, service: PreviewService = previewService): void {
  const onFrame = useEffectEvent((frame: PreviewFrame) => handlers.onFrame?.(frame));
  const onClear = useEffectEvent(() => handlers.onClear?.());
  const subscription = useRef<PreviewSubscription | null>(null);
  const rate = useRef(rateHz);
  const enabled = rateHz > 0;

  useEffect(() => {
    if (!enabled) return;
    const sub = service.subscribe({ rateHz: rate.current, onFrame: (frame) => onFrame(frame), onClear: () => onClear() });
    subscription.current = sub;
    return () => {
      subscription.current = null;
      sub.unsubscribe();
    };
  }, [service, enabled]);

  useEffect(() => {
    rate.current = rateHz;
    subscription.current?.setRate(rateHz);
  }, [rateHz]);
}
