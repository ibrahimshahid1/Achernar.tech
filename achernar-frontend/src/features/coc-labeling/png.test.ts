import { describe, expect, it } from "vitest";
import { adler32, bytesToBase64, crc32, decodeGrayPng, encodeGrayPng, zlibStored } from "./png";

function fromBase64(text: string): Uint8Array {
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
}

// 13x9 grayscale written by Pillow 12.3 (rows use the Sub, Up and None filters).
const PILLOW_PNG = "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAJCAAAAADMEfm2AAAAI0lEQVR4nGNkEEYCTOzIgIkZGTBxIwMGBkam/wisjMcUPDwA0JAHIrsAzHwAAAAASUVORK5CYII=";
const PILLOW_VALUES = [0, 19, 38, 57, 76, 95, 114, 133, 152, 171, 190, 209, 228, 7, 26, 45, 64, 83, 102, 121, 140, 159, 178, 197, 216, 235, 10, 29, 48, 67, 86, 105, 124, 143, 162, 181, 200, 219, 238, 21, 40, 59, 78, 97, 116, 135, 154, 173, 192, 211, 230, 249, 0, 1, 2, 255, 0, 1, 2, 255, 0, 1, 2, 255, 0, 35, 54, 73, 92, 111, 130, 149, 168, 187, 206, 225, 244, 7, 42, 61, 80, 99, 118, 137, 156, 175, 194, 213, 232, 251, 14, 49, 68, 87, 106, 125, 144, 163, 182, 201, 220, 239, 2, 21, 56, 75, 94, 113, 132, 151, 170, 189, 208, 227, 246, 9, 28];
// 3x2 RGB written by Pillow.
const PILLOW_RGB = "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAC0lEQVR4nGNgwAQAABQAAX3+Hu4AAAAASUVORK5CYII=";

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/** Build a grayscale PNG whose rows all use one filter type (exercises the decoder's unfiltering). */
async function filteredPng(width: number, height: number, pixels: Uint8Array, filter: number): Promise<Uint8Array> {
  const plain = await encodeGrayPng(width, height, pixels);
  const raw = new Uint8Array((width + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width + 1)] = filter;
    for (let x = 0; x < width; x++) {
      const v = pixels[y * width + x];
      const a = x ? pixels[y * width + x - 1] : 0;
      const b = y ? pixels[(y - 1) * width + x] : 0;
      const c = x && y ? pixels[(y - 1) * width + x - 1] : 0;
      const predictor = [0, a, b, (a + b) >> 1, paeth(a, b, c)][filter];
      raw[y * (width + 1) + 1 + x] = (v - predictor) & 0xff;
    }
  }
  // Swap the IDAT for one holding the filtered rows (stored zlib blocks).
  const idat = zlibStored(raw);
  const header = plain.subarray(0, 8 + 25);
  const chunk = new Uint8Array(12 + idat.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, idat.length);
  chunk.set([73, 68, 65, 84], 4);
  chunk.set(idat, 8);
  view.setUint32(8 + idat.length, crc32(chunk, 4, 8 + idat.length));
  const end = Uint8Array.of(0, 0, 0, 0, 73, 69, 78, 68, 0xae, 0x42, 0x60, 0x82);
  const out = new Uint8Array(header.length + chunk.length + end.length);
  out.set(header);
  out.set(chunk, header.length);
  out.set(end, header.length + chunk.length);
  return out;
}

describe("png checksums", () => {
  it("match the PNG and zlib reference values", () => {
    expect(crc32(new TextEncoder().encode("IEND"))).toBe(0xae426082);
    expect(adler32(new TextEncoder().encode("Wikipedia"))).toBe(0x11e60398);
  });
});

describe("encodeGrayPng / decodeGrayPng", () => {
  it("round-trips exact label integers at native size", async () => {
    const width = 37, height = 23;
    const pixels = new Uint8Array(width * height).map((_, i) => [0, 1, 2, 255][(i * 7 + (i >> 3)) % 4]);
    const png = await encodeGrayPng(width, height, pixels);
    expect(Array.from(png.subarray(1, 4))).toEqual([80, 78, 71]);
    expect(png[8 + 8 + 8]).toBe(8); // bit depth
    expect(png[8 + 8 + 9]).toBe(0); // colour type grayscale
    const decoded = await decodeGrayPng(png);
    expect(decoded.width).toBe(width);
    expect(decoded.height).toBe(height);
    expect(Array.from(decoded.pixels)).toEqual(Array.from(pixels));
  });

  it("decodes Pillow output exactly", async () => {
    const decoded = await decodeGrayPng(fromBase64(PILLOW_PNG));
    expect([decoded.width, decoded.height]).toEqual([13, 9]);
    expect(Array.from(decoded.pixels)).toEqual(PILLOW_VALUES);
  });

  it.each([0, 1, 2, 3, 4])("undoes row filter type %i", async (filter) => {
    const width = 11, height = 6;
    const pixels = new Uint8Array(width * height).map((_, i) => (i * 37 + (i % 5) * 91) & 0xff);
    const decoded = await decodeGrayPng(await filteredPng(width, height, pixels, filter));
    expect(Array.from(decoded.pixels)).toEqual(Array.from(pixels));
  });

  it("refuses colour PNGs, bad checksums and non-PNG bytes", async () => {
    await expect(decodeGrayPng(fromBase64(PILLOW_RGB))).rejects.toThrow(/8-bit single-channel grayscale.*colour type 2/);
    const corrupt = fromBase64(PILLOW_PNG);
    corrupt[40] ^= 0xff;
    await expect(decodeGrayPng(corrupt)).rejects.toThrow(/CRC/);
    await expect(decodeGrayPng(new Uint8Array([1, 2, 3]))).rejects.toThrow("Not a PNG file");
  });

  it("refuses a pixel count that does not match the size", async () => {
    await expect(encodeGrayPng(4, 4, new Uint8Array(15))).rejects.toThrow(/Expected 16 pixels/);
  });
});

describe("zlibStored and base64", () => {
  it("produces a zlib stream that inflates to the input, across block boundaries", async () => {
    const data = new Uint8Array(70_000).map((_, i) => i % 251);
    const stream = new Blob([zlibStored(data)]).stream().pipeThrough(new DecompressionStream("deflate"));
    const inflated = new Uint8Array(await new Response(stream).arrayBuffer());
    expect(inflated.length).toBe(data.length);
    expect(inflated.every((v, i) => v === data[i])).toBe(true);
  });

  it("base64-encodes bytes without a data-URL prefix", () => {
    expect(bytesToBase64(Uint8Array.of(0, 255, 1, 2))).toBe("AP8BAg==");
    const large = new Uint8Array(100_000).fill(7);
    expect(atob(bytesToBase64(large)).length).toBe(100_000);
  });
});
