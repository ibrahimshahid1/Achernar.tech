/**
 * Exact 8-bit grayscale PNG encode and decode for COC label layers.
 *
 * Label values are integers (sky 0, cloud 1, contamination 2, unknown 255;
 * region 0 or 255), so they never pass through <img>, a canvas or colour
 * management. Only non-interlaced 8-bit grayscale (colour type 0) is accepted.
 */

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

let crcTable: Uint32Array | null = null;

function table(): Uint32Array {
  if (crcTable) return crcTable;
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  crcTable = t;
  return t;
}

export function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  const t = table();
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = t[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(i + 5552, bytes.length);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** A zlib stream of stored (uncompressed) deflate blocks: exact and synchronous. */
export function zlibStored(data: Uint8Array): Uint8Array<ArrayBuffer> {
  const blocks = Math.max(1, Math.ceil(data.length / 65535));
  const out = new Uint8Array(2 + data.length + blocks * 5 + 4);
  out[0] = 0x78;
  out[1] = 0x01;
  let o = 2;
  for (let b = 0; b < blocks; b++) {
    const start = b * 65535;
    const length = Math.min(65535, data.length - start);
    out[o++] = b === blocks - 1 ? 1 : 0;
    out[o++] = length & 0xff;
    out[o++] = length >>> 8;
    out[o++] = ~length & 0xff;
    out[o++] = (~length >>> 8) & 0xff;
    out.set(data.subarray(start, start + length), o);
    o += length;
  }
  const check = adler32(data);
  out[o++] = check >>> 24;
  out[o++] = (check >>> 16) & 0xff;
  out[o++] = (check >>> 8) & 0xff;
  out[o] = check & 0xff;
  return out;
}

async function pipe(data: Uint8Array, transform: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  const stream = new Blob([data.slice()]).stream().pipeThrough(transform);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function zlibDeflate(data: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  if (typeof CompressionStream === "function") {
    try {
      return await pipe(data, new CompressionStream("deflate"));
    } catch {
      // Fall back to stored blocks: larger, still exact.
    }
  }
  return zlibStored(data);
}

async function zlibInflate(data: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  if (typeof DecompressionStream !== "function") {
    throw new Error("This browser cannot decompress PNG label files (DecompressionStream is unavailable)");
  }
  try {
    return await pipe(data, new DecompressionStream("deflate"));
  } catch (error) {
    throw new Error(`PNG image data could not be decompressed: ${error instanceof Error ? error.message : String(error)}`,
      { cause: error });
  }
}

function concat(parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

function chunk(type: string, data: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

export interface GrayImage {
  width: number;
  height: number;
  pixels: Uint8Array;
}

/** Encode width x height 8-bit values as a single-channel grayscale PNG. */
export async function encodeGrayPng(width: number, height: number, pixels: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    throw new Error(`Invalid PNG size ${width}x${height}`);
  }
  if (pixels.length !== width * height) {
    throw new Error(`Expected ${width * height} pixels for ${width}x${height}, got ${pixels.length}`);
  }
  // Filter type 0 (none) on every row; the scanlines are copied synchronously.
  const raw = new Uint8Array((width + 1) * height);
  for (let y = 0; y < height; y++) raw.set(pixels.subarray(y * width, (y + 1) * width), y * (width + 1) + 1);
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  header[8] = 8; // bit depth
  header[9] = 0; // colour type: grayscale
  const idat = await zlibDeflate(raw);
  return concat([SIGNATURE, chunk("IHDR", header), chunk("IDAT", idat), chunk("IEND", new Uint8Array(0))]);
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Decode a non-interlaced 8-bit grayscale PNG to its exact integer values. */
export async function decodeGrayPng(bytes: Uint8Array): Promise<GrayImage> {
  for (let i = 0; i < SIGNATURE.length; i++) {
    if (bytes[i] !== SIGNATURE[i]) throw new Error("Not a PNG file");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;
  let width = 0;
  let height = 0;
  let sawHeader = false;
  let ended = false;
  const idat: Uint8Array[] = [];
  while (offset < bytes.length) {
    if (offset + 12 > bytes.length) throw new Error("PNG is truncated");
    const length = view.getUint32(offset);
    const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
    const start = offset + 8;
    const end = start + length;
    if (end + 4 > bytes.length) throw new Error("PNG is truncated");
    if (crc32(bytes, offset + 4, end) !== view.getUint32(end)) throw new Error(`PNG chunk ${type} failed its CRC check`);
    if (!sawHeader && type !== "IHDR") throw new Error("PNG must start with an IHDR chunk");
    if (type === "IHDR") {
      if (length !== 13) throw new Error("PNG IHDR chunk has the wrong length");
      width = view.getUint32(start);
      height = view.getUint32(start + 4);
      const [depth, colour, compression, filter, interlace] = bytes.subarray(start + 8, start + 13);
      if (depth !== 8 || colour !== 0) {
        throw new Error(`Label PNG must be 8-bit single-channel grayscale; got bit depth ${depth}, colour type ${colour}`);
      }
      if (compression !== 0 || filter !== 0) throw new Error("PNG uses an unknown compression or filter method");
      if (interlace !== 0) throw new Error("Interlaced label PNGs are not supported");
      if (width < 1 || height < 1) throw new Error("PNG has no pixels");
      sawHeader = true;
    } else if (type === "IDAT") {
      idat.push(bytes.subarray(start, end));
    } else if (type === "IEND") {
      ended = true;
      break;
    } else if (type === "PLTE") {
      throw new Error("A grayscale label PNG must not carry a palette");
    } else if ((bytes[offset + 4] & 0x20) === 0) {
      throw new Error(`Unsupported critical PNG chunk ${type}`);
    }
    offset = end + 4;
  }
  if (!sawHeader || !ended || idat.length === 0) throw new Error("PNG is incomplete");
  const raw = await zlibInflate(concat(idat));
  const stride = width + 1;
  if (raw.length !== stride * height) throw new Error("PNG image data has the wrong length");
  const pixels = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * stride];
    const src = y * stride + 1;
    const row = y * width;
    const up = row - width;
    for (let x = 0; x < width; x++) {
      const a = x > 0 ? pixels[row + x - 1] : 0;
      const b = y > 0 ? pixels[up + x] : 0;
      const c = x > 0 && y > 0 ? pixels[up + x - 1] : 0;
      const s = raw[src + x];
      let value: number;
      switch (filter) {
        case 0: value = s; break;
        case 1: value = s + a; break;
        case 2: value = s + b; break;
        case 3: value = s + ((a + b) >> 1); break;
        case 4: value = s + paeth(a, b, c); break;
        default: throw new Error(`PNG row ${y} uses unknown filter type ${filter}`);
      }
      pixels[row + x] = value & 0xff;
    }
  }
  return { width, height, pixels };
}

/** Base64 without data-URL prefix, for JSON request bodies. */
export function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}
