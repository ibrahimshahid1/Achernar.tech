import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { useThemeTokens, useAmbientTheme, wellThemeFor } from "@/lib/theme/useThemeTokens";
import { useObserveStore } from "../observeStore";
import { useViewerHud } from "../viewer/hudStore";
import { channels, sampleFrame, type Channel, type Histogram } from "./histogram";

function useHistogram() {
  const viewer = useObserveStore((s) => s.viewer);
  const visible = useViewerHud((s) => s.hasImage);
  const [sample, setSample] = useState<Histogram | null>(null);
  const [fallback, setFallback] = useState(
    () => typeof OffscreenCanvas === "undefined" || typeof Worker === "undefined",
  );
  useEffect(() => {
    if (!visible || !viewer) return;
    let worker: Worker | undefined,
      stopped = false,
      pending = false;
    let previous: ReturnType<typeof viewer.displayedFrame> = null;
    const surface = document.createElement("canvas");
    function finish(result: Histogram | null) {
      pending = false;
      if (!stopped) setSample(result);
    }
    if (!fallback) {
      try {
        worker = new Worker(new URL("./histogram.worker.ts", import.meta.url), { type: "module" });
        worker.onmessage = ({ data }: MessageEvent<Histogram | null>) => (data ? finish(data) : setFallback(true));
        worker.onerror = () => setFallback(true);
      } catch {
        queueMicrotask(() => {
          if (!stopped) setFallback(true);
        });
        return () => {
          stopped = true;
        };
      }
    }
    const tick = () => {
      if (pending || document.hidden) return;
      const frame = viewer.displayedFrame();
      if (frame === previous) return;
      previous = frame;
      if (!frame) return finish(null);
      pending = true;
      if (worker) worker.postMessage(frame);
      else void sampleFrame(frame, surface).then(finish, () => finish(null));
    };
    tick();
    const timer = window.setInterval(tick, fallback ? 1000 : 500);
    return () => {
      stopped = true;
      window.clearInterval(timer);
      worker?.terminate();
    };
  }, [viewer, visible, fallback]);
  return { sample: visible ? sample : null, fallback };
}

export function HistogramPanel() {
  const { sample, fallback } = useHistogram();
  const frozen = useObserveStore((s) => s.frozenAt !== null);
  const [channel, select] = useState<Channel>("Luma");
  const [log, setLog] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const ambient = useAmbientTheme(canvas);
  const { tokens } = useThemeTokens(canvas);
  const bins = sample?.bins[channel];
  useLayoutEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !tokens) return;
    ctx.fillStyle = tokens.plot;
    ctx.fillRect(0, 0, 512, 160);
    ctx.fillStyle = tokens.vizGrid;
    for (let x = 128; x < 512; x += 128) ctx.fillRect(x, 0, 1, 160);
    if (!bins) return;
    const scale = (x: number) => (log ? Math.log1p(x) : x);
    const max = scale(Math.max(1, ...bins));
    ctx.fillStyle = { Luma: tokens.wellFg, R: tokens.viz[7], G: tokens.viz[3], B: tokens.viz[0] }[channel];
    bins.forEach((n, i) => {
      const height = Math.ceil((154 * scale(n)) / max);
      ctx.fillRect(2 * i, 160 - height, 2, height);
    });
  }, [tokens, channel, bins, log]);
  const clipped = (i: number) => (sample?.count && bins ? ((100 * bins[i]) / sample.count).toFixed(2) + "%" : "—");
  return (
    <div className="grid min-w-0 gap-2">
      <div className="flex flex-wrap gap-1" role="group" aria-label="Histogram channel">
        {channels.map((c) => (
          <Button
            key={c}
            variant="outline"
            size="sm"
            className="aria-pressed:bg-selection"
            aria-pressed={channel === c}
            onClick={() => select(c)}
          >
            {c}
          </Button>
        ))}
        <Button variant="ghost" size="sm" className="ms-auto" aria-pressed={log} onClick={() => setLog(!log)}>
          {log ? "Log" : "Linear"}
        </Button>
      </div>
      <div>
        <canvas
          ref={canvas}
          width={512}
          height={160}
          className="w-full"
          data-theme={wellThemeFor(ambient ?? "graphite")}
          data-night="authored"
          role="img"
          aria-label={channel + " histogram, 256 bins, " + (log ? "log" : "linear") + " scale"}
        />
        <div className="flex justify-between font-mono text-xs text-fg-secondary">
          <span>0%</span>
          <span>50%</span>
          <span>100%</span>
        </div>
      </div>
      <div className="flex flex-wrap justify-between gap-1 font-mono text-xs">
        <span>At 0 · {clipped(0)}</span>
        <span>At 255 · {clipped(255)}</span>
      </div>
      <p className="text-xs text-fg-secondary">
        {sample
          ? "Sampled 1:6 · 8-bit preview before stretch · " + (frozen ? "Frozen" : fallback ? "1×/s" : "2×/s")
          : "Waiting for preview"}
      </p>
    </div>
  );
}
