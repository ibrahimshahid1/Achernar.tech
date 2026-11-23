import { describe, expect, it } from "vitest";
import {
  blankLayers, clearOutside, CLOUD, CONTAMINATION, fillPolygon, firstInvalid, layerStats, MASK_VALUES, newResult,
  paintSegment, REGION_IN, SKY, stampDisc, UNKNOWN, type LabelLayers,
} from "./layers";

function grid(layers: LabelLayers, layer: "mask" | "region"): string[] {
  const rows: string[] = [];
  const buffer = layers[layer];
  for (let y = 0; y < layers.height; y++) {
    let row = "";
    for (let x = 0; x < layers.width; x++) {
      const v = buffer[y * layers.width + x];
      row += layer === "region" ? (v ? "#" : ".") : v === UNKNOWN ? "." : String(v);
    }
    rows.push(row);
  }
  return rows;
}

function withRegion(width: number, height: number, inside: (x: number, y: number) => boolean): LabelLayers {
  const layers = blankLayers(width, height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (inside(x, y)) layers.region[y * width + x] = REGION_IN;
  return layers;
}

describe("blank layers", () => {
  it("start all-unknown with an empty region, like a prepared packet", () => {
    const layers = blankLayers(4, 3);
    expect(layers.mask.every((v) => v === UNKNOWN)).toBe(true);
    expect(layers.region.every((v) => v === 0)).toBe(true);
    expect(layerStats(layers)).toMatchObject({ regionPixels: 0, labelled: 0, outside: 0 });
  });
});

describe("brush", () => {
  it("paints exactly the pixel under a 1 px brush, wherever in the pixel it lands", () => {
    for (const [cx, cy] of [[2, 1], [2.99, 1.01], [2.5, 1.5]]) {
      const layers = blankLayers(5, 3);
      const result = newResult();
      stampDisc(layers, "region", REGION_IN, cx, cy, 1, result);
      expect(grid(layers, "region")).toEqual([".....", "..#..", "....."]);
      expect(result.rect).not.toBeNull();
      expect(result.written).toBe(1);
    }
  });

  it("paints a disc of pixel centres within the radius", () => {
    const layers = blankLayers(7, 7);
    stampDisc(layers, "region", REGION_IN, 3.5, 3.5, 5, newResult());
    expect(grid(layers, "region")).toEqual([".......", "..###..", ".#####.", ".#####.", ".#####.", "..###..", "......."]);
  });

  it("leaves no gaps along a fast stroke", () => {
    const layers = blankLayers(20, 3);
    paintSegment(layers, "region", REGION_IN, { x: 0.5, y: 1.5 }, { x: 19.5, y: 1.5 }, 1, newResult());
    expect(grid(layers, "region")[1]).toBe("#".repeat(20));
  });

  it("writes class labels only inside the region and reports what it refused", () => {
    const layers = withRegion(6, 1, (x) => x >= 3);
    const result = newResult();
    paintSegment(layers, "mask", CLOUD, { x: 0.5, y: 0.5 }, { x: 5.5, y: 0.5 }, 1, result);
    stampDisc(layers, "mask", CLOUD, 0.5, 0.5, 1, result);
    expect(grid(layers, "mask")).toEqual(["...111"]);
    expect(result.blocked).toBeGreaterThan(0);
    expect(layerStats(layers).outside).toBe(0);
  });

  it("lets the unknown eraser write 255 everywhere", () => {
    const layers = withRegion(4, 1, () => false);
    layers.mask.set([SKY, CLOUD, CONTAMINATION, UNKNOWN]);
    const result = newResult();
    paintSegment(layers, "mask", UNKNOWN, { x: 0.5, y: 0.5 }, { x: 3.5, y: 0.5 }, 1, result);
    expect(grid(layers, "mask")).toEqual(["...."]);
    expect(result.blocked).toBe(0);
    expect(result.written).toBe(3);
  });
});

describe("polygon fill", () => {
  it("fills pixels whose centres are inside", () => {
    const layers = blankLayers(6, 5);
    fillPolygon(layers, "region", REGION_IN, [{ x: 1, y: 1 }, { x: 5, y: 1 }, { x: 5, y: 4 }, { x: 1, y: 4 }], newResult());
    expect(grid(layers, "region")).toEqual(["......", ".####.", ".####.", ".####.", "......"]);
  });

  it("clips to the image when corners lie outside it", () => {
    const layers = blankLayers(3, 2);
    const result = newResult();
    fillPolygon(layers, "region", REGION_IN, [{ x: -5, y: -5 }, { x: 10, y: -5 }, { x: 10, y: 10 }, { x: -5, y: 10 }], result);
    expect(grid(layers, "region")).toEqual(["###", "###"]);
    expect(result.rect).toEqual({ x0: 0, y0: 0, x1: 3, y1: 2 });
  });

  it("fills a self-crossing lasso without holes (nonzero winding)", () => {
    const layers = blankLayers(9, 9);
    // A pentagram drawn as one loop; even-odd would leave its centre empty.
    const star = [0, 2, 4, 1, 3].map((k) => {
      const a = -Math.PI / 2 + (k * 2 * Math.PI) / 5;
      return { x: 4.5 + 4.4 * Math.cos(a), y: 4.6 + 4.4 * Math.sin(a) };
    });
    fillPolygon(layers, "region", REGION_IN, star, newResult());
    expect(layers.region[4 * 9 + 4]).toBe(REGION_IN);
  });

  it("does nothing for fewer than three points", () => {
    const layers = blankLayers(3, 3);
    const result = newResult();
    fillPolygon(layers, "region", REGION_IN, [{ x: 0, y: 0 }, { x: 3, y: 3 }], result);
    expect(result).toEqual({ rect: null, written: 0, blocked: 0 });
  });
});

describe("outside-region check", () => {
  it("counts labels outside the region and clearOutside sets only those to unknown", () => {
    const layers = withRegion(4, 2, (x) => x < 2);
    layers.mask.set([SKY, CLOUD, CONTAMINATION, UNKNOWN, SKY, UNKNOWN, CLOUD, SKY]);
    expect(layerStats(layers)).toEqual({ regionPixels: 4, labelled: 6, sky: 3, cloud: 2, contamination: 1, outside: 3, invalid: 0 });
    const result = newResult();
    clearOutside(layers, result);
    expect(result.written).toBe(3);
    expect(grid(layers, "mask")).toEqual(["01..", "0..."]);
    expect(layerStats(layers).outside).toBe(0);
  });

  it("finds values outside the ontology", () => {
    expect(firstInvalid(Uint8Array.of(0, 1, 2, 255), MASK_VALUES)).toBe(-1);
    expect(firstInvalid(Uint8Array.of(0, 3, 255), MASK_VALUES)).toBe(1);
  });
});
