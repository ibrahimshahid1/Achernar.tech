// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { createCanvas2DRenderer } from "./canvas2dRenderer";
import { createRenderer } from "./createRenderer";
import { parseHexColour, type ImageRenderer } from "./renderer";

/*
 * jsdom has no WebGL: the selection logic and the Canvas2D path are tested
 * with mocks behind the ImageRenderer interface (plan 6.1.2 "Renderers").
 */

function fakeRenderer(kind: "webgl2" | "canvas2d"): ImageRenderer {
  return {
    kind,
    supportsStretch: kind === "webgl2",
    upload: vi.fn(),
    clear: vi.fn(),
    resize: vi.fn(),
    draw: vi.fn(),
    readPixel: vi.fn(() => null),
    hasFrame: () => false,
    dispose: vi.fn(),
  };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("renderer selection", () => {
  it("uses WebGL2 when it is available", () => {
    const canvas = document.createElement("canvas");
    const webgl = fakeRenderer("webgl2");
    const result = createRenderer(canvas, "webgl2", {}, { webgl2: () => webgl, canvas2d: () => fakeRenderer("canvas2d") });
    expect(result.renderer).toBe(webgl);
  });

  it("falls back to Canvas2D on the same canvas when WebGL2 is unavailable", () => {
    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue(null);
    const flat = fakeRenderer("canvas2d");
    const result = createRenderer(canvas, "webgl2", {}, { webgl2: () => null, canvas2d: () => flat });
    expect(result.renderer).toBe(flat);
  });

  it("asks for a fresh canvas when WebGL2 failed after binding a context", () => {
    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue({} as RenderingContext);
    const canvas2d = vi.fn(() => fakeRenderer("canvas2d"));
    const result = createRenderer(canvas, "webgl2", {}, { webgl2: () => null, canvas2d });
    expect(result).toEqual({ renderer: null, retryWith: "canvas2d" });
    expect(canvas2d).not.toHaveBeenCalled();
  });

  it("goes straight to Canvas2D after a lost context", () => {
    const canvas = document.createElement("canvas");
    const webgl2 = vi.fn(() => fakeRenderer("webgl2"));
    const result = createRenderer(canvas, "canvas2d", {}, { webgl2, canvas2d: () => fakeRenderer("canvas2d") });
    expect(webgl2).not.toHaveBeenCalled();
    expect(result.renderer?.kind).toBe("canvas2d");
  });

  it("parses token hex colours for the clear colour", () => {
    expect(parseHexColour("#080808")).toEqual([8 / 255, 8 / 255, 8 / 255]);
    expect(parseHexColour("#f00")).toEqual([1, 0, 0]);
    expect(parseHexColour("oklch(0.5 0 0)")).toEqual([0, 0, 0]);
  });
});

describe("Canvas2D renderer", () => {
  function mockContext() {
    return {
      setTransform: vi.fn(),
      fillRect: vi.fn(),
      drawImage: vi.fn(),
      getImageData: vi.fn(() => ({ data: new Uint8ClampedArray([18, 21, 30, 255]) })),
      fillStyle: "",
      imageSmoothingEnabled: true,
    };
  }

  it("draws the frame through the view transform, nearest at 100% and above, with no stretch", () => {
    const view = mockContext();
    const source = mockContext();
    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue(view as unknown as RenderingContext);
    const realCreate = document.createElement.bind(document);
    vi.spyOn(document, "createElement").mockImplementation((tag: string) => {
      const el = realCreate(tag);
      if (tag === "canvas") vi.spyOn(el as HTMLCanvasElement, "getContext").mockReturnValue(source as unknown as RenderingContext);
      return el;
    });

    const renderer = createCanvas2DRenderer(canvas)!;
    expect(renderer.kind).toBe("canvas2d");
    expect(renderer.supportsStretch).toBe(false);
    const frame = { width: 960, height: 640 } as unknown as ImageBitmap;
    renderer.upload(frame, 960, 640);
    expect(source.drawImage).toHaveBeenCalledWith(frame, 0, 0, 960, 640);
    expect(renderer.hasFrame()).toBe(true);

    renderer.draw({ scale: 2, offsetX: -10, offsetY: 5, background: "#080808", nearest: true, stretch: { black: 0, mid: 0.2, white: 1 }, night: true });
    expect(view.fillStyle).toBe("#080808");
    expect(view.imageSmoothingEnabled).toBe(false);
    expect(view.setTransform).toHaveBeenCalledWith(2, 0, 0, 2, -10, 5);
    expect(view.drawImage).toHaveBeenCalledTimes(1);

    expect(renderer.readPixel(412, 233)).toEqual([18, 21, 30]);
    expect(renderer.readPixel(2000, 1)).toBeNull();
    renderer.clear();
    expect(renderer.readPixel(412, 233)).toBeNull();
  });
});
