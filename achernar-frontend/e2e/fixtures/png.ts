/*
 * A minimal PNG reader for the Night purity check (plan 9.3): 8-bit RGB or
 * RGBA, non-interlaced, which is what Playwright's screenshots are. It
 * returns the maximum of each channel, the only thing the check needs.
 */

import { inflateSync } from "node:zlib";

export interface ChannelMax {
  r: number;
  g: number;
  b: number;
  width: number;
  height: number;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

export function channelMax(png: Buffer): ChannelMax {
  if (png.readUInt32BE(0) !== 0x89504e47) throw new Error("not a PNG");
  let offset = 8;
  let width = 0;
  let height = 0;
  let colorType = 0;
  const idat: Buffer[] = [];
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const type = png.toString("ascii", offset + 4, offset + 8);
    const data = png.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      const depth = data[8];
      colorType = data[9];
      if (depth !== 8 || (colorType !== 2 && colorType !== 6) || data[12] !== 0) {
        throw new Error(`unsupported PNG (depth ${depth}, colour type ${colorType}, interlace ${data[12]})`);
      }
    } else if (type === "IDAT") {
      idat.push(data);
    } else if (type === "IEND") {
      break;
    }
    offset += 12 + length;
  }
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const raw = inflateSync(Buffer.concat(idat));
  const line = Buffer.alloc(stride);
  const prev = Buffer.alloc(stride);
  let r = 0;
  let g = 0;
  let b = 0;
  for (let y = 0; y < height; y++) {
    const start = y * (stride + 1);
    const filter = raw[start];
    for (let x = 0; x < stride; x++) {
      const v = raw[start + 1 + x];
      const left = x >= bpp ? line[x - bpp] : 0;
      const up = prev[x];
      const upLeft = x >= bpp ? prev[x - bpp] : 0;
      line[x] = filter === 0 ? v
        : filter === 1 ? v + left
        : filter === 2 ? v + up
        : filter === 3 ? v + ((left + up) >> 1)
        : v + paeth(left, up, upLeft);
    }
    for (let x = 0; x < stride; x += bpp) {
      if (line[x] > r) r = line[x];
      if (line[x + 1] > g) g = line[x + 1];
      if (line[x + 2] > b) b = line[x + 2];
    }
    line.copy(prev);
  }
  return { r, g, b, width, height };
}
