import { describe, expect, it, vi } from "vitest";
import type { PreviewFrame } from "@/lib/preview/previewService";
import type { DrawParams, ImageRenderer } from "@/lib/preview/renderer";
import { MEASURE_DRAW, MEASURE_UPLOAD, ViewerEngine } from "./engine";
import type { ViewerHud } from "./hudStore";

function renderer(kind: "webgl2" | "canvas2d" = "webgl2") {
  let has = false;
  const draws: DrawParams[] = [];
  const r: ImageRenderer & { draws: DrawParams[] } = {
    kind,
    supportsStretch: kind === "webgl2",
    upload: vi.fn(() => {
      has = true;
    }),
    clear: vi.fn(() => {
      has = false;
    }),
    resize: vi.fn(),
    draw: vi.fn((p: DrawParams) => draws.push(p)),
    readPixel: vi.fn(() => [1, 2, 3] as [number, number, number]),
    hasFrame: () => has,
    dispose: vi.fn(),
    draws,
  };
  return r;
}

function frame(timestampMs = 1000, width = 960, height = 640): PreviewFrame {
  return {
    image: { width, height, close: vi.fn() },
    width,
    height,
    timestampMs,
    receivedAt: timestampMs + 5,
    bytes: new ArrayBuffer(8),
    mimeType: "image/jpeg",
    transport: "socket",
  };
}

function setup(kind: "webgl2" | "canvas2d" = "webgl2") {
  let t = 0;
  const raf: Array<() => void> = [];
  const huds: ViewerHud[] = [];
  const measures: Array<[string, number, number]> = [];
  const engine = new ViewerEngine({
    publishHud: (hud) => huds.push(hud),
    monoNow: () => (t += 1),
    requestFrame: (cb) => raf.push(cb),
    cancelFrame: () => undefined,
    measure: (name, start, end) => measures.push([name, start, end]),
    clearMeasures: () => undefined,
  });
  const r = renderer(kind);
  engine.attach(r);
  engine.resize(824, 550, 2);
  const flush = () => {
    while (raf.length) raf.shift()!();
  };
  return { engine, r, raf, huds, measures, flush };
}

describe("viewer engine", () => {
  it("uploads each frame synchronously, draws once per animation frame, and measures both", () => {
    const { engine, r, flush, measures } = setup();
    engine.onFrame(frame(1000));
    engine.onFrame(frame(1033));
    expect(r.upload).toHaveBeenCalledTimes(2);
    flush();
    expect(r.draw).toHaveBeenCalledTimes(1);
    expect(measures.map((m) => m[0])).toEqual([MEASURE_UPLOAD, MEASURE_UPLOAD, MEASURE_DRAW]);
  });

  it("fits the first frame and keeps Fit sticky across resizes", () => {
    const { engine, r, flush } = setup();
    engine.onFrame(frame());
    flush();
    const fitScale = (824 / 960) * 2;
    expect(r.draws.at(-1)!.scale).toBeCloseTo(fitScale, 6);
    // At DPR 2 a Fit of 86% CSS is 172% device: nearest-neighbour.
    expect(r.draws.at(-1)!.nearest).toBe(true);
    engine.resize(400, 300, 1);
    flush();
    expect(r.draws.at(-1)!.nearest).toBe(false);
    engine.resize(1200, 800, 2);
    flush();
    expect(r.draws.at(-1)!.scale).toBeCloseTo((1200 / 960) * 2, 6);
    expect(engine.isFit()).toBe(true);
  });

  it("100% is one image pixel per device pixel and samples nearest", () => {
    const { engine, r, flush } = setup();
    engine.onFrame(frame());
    engine.actual();
    flush();
    expect(r.draws.at(-1)!.scale).toBeCloseTo(1, 6);
    expect(r.draws.at(-1)!.nearest).toBe(true);
    expect(engine.isFit()).toBe(false);
    engine.toggleFitActual();
    expect(engine.isFit()).toBe(true);
  });

  it("holds the texture while frozen, and clears on unfreeze when the stream has no frame", () => {
    const { engine, r } = setup();
    engine.onFrame(frame(1000));
    engine.setFrozen(true, true);
    engine.onFrame(frame(2000));
    engine.onClear();
    expect(r.upload).toHaveBeenCalledTimes(1);
    expect(r.clear).not.toHaveBeenCalled();
    expect(engine.displayedFrame()?.timestampMs).toBe(1000);
    engine.setFrozen(false, false);
    expect(r.clear).toHaveBeenCalledTimes(1);
    expect(engine.displayedFrame()).toBeNull();
  });

  it("passes the night uniform and Boost only to a renderer that can stretch", () => {
    const { engine, r, flush } = setup("canvas2d");
    engine.setNight(true);
    engine.setStretch("boost");
    engine.onFrame(frame());
    flush();
    expect(r.draws.at(-1)!.night).toBe(true);
    expect(r.draws.at(-1)!.stretch).toBeNull();
  });

  it("reads the cursor pixel only when the HUD flushes (4 Hz), in image px", () => {
    vi.useFakeTimers();
    try {
      const { engine, r, huds } = setup();
      engine.onFrame(frame());
      for (let i = 0; i < 50; i += 1) engine.pointer(100 + i, 200);
      expect(r.readPixel).not.toHaveBeenCalled();
      vi.advanceTimersByTime(300);
      expect(r.readPixel).toHaveBeenCalledTimes(1);
      const hud = huds.at(-1)!;
      expect(hud.hasImage).toBe(true);
      expect(hud.cursor?.rgb).toEqual([1, 2, 3]);
      expect(engine.imagePoint(10, 10)).toEqual({ x: 11, y: 11 });
      expect(engine.imagePoint(-5, 0)).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps the displayed frame's original bytes for Save", () => {
    const { engine } = setup();
    expect(engine.displayedFrame()).toBeNull();
    const f = frame(1234);
    engine.onFrame(f);
    expect(engine.displayedFrame()?.bytes).toBe(f.bytes);
    engine.onClear();
    expect(engine.displayedFrame()).toBeNull();
  });
});

it("keeps fixed display parameters across frames and leaves saved bytes alone",()=>{
  const {engine}=setup();
  const params={black:0.05,mid:0.2,white:0.85};
  engine.setStretch("manual",params);
  const f=frame();
  engine.onFrame(f);
  expect(engine.drawParams().stretch).toEqual(params);
  expect(engine.displayedFrame()?.bytes).toBe(f.bytes);
  engine.setStretch("boost",params);
  engine.onFrame(frame(2000));
  expect(engine.drawParams().stretch).toEqual(params);
  engine.setStretch("off");
  expect(engine.drawParams().stretch).toBeNull();
  const basic=setup("canvas2d").engine;
  basic.setStretch("manual",params);
  expect(basic.drawParams().stretch).toBeNull();
});
