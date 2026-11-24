/*
 * The WebGL2 renderer (redesign plan 6.1.2, 3.4): one RGBA8 texture, one
 * quad placed by a view transform, the Boost transfer function and the Night
 * luma-to-red mapping in the fragment shader. Nearest-neighbour sampling at
 * 100% and above. A lost context is reported once; the viewport then swaps to
 * Canvas2D on a fresh canvas.
 */

import { parseHexColour, type DrawParams, type FrameSource, type ImageRenderer, type RendererOptions } from "./renderer";

const VERTEX = `#version 300 es
in vec2 a_pos;
uniform vec4 u_rect;
out vec2 v_uv;
void main() {
  v_uv = a_pos;
  gl_Position = vec4(mix(u_rect.x, u_rect.z, a_pos.x), mix(u_rect.y, u_rect.w, a_pos.y), 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform bool u_stretch;
uniform vec3 u_points;
uniform bool u_night;
in vec2 v_uv;
out vec4 outColor;
float mtf(float m, float x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m);
}
void main() {
  vec3 c = texture(u_tex, v_uv).rgb;
  if (u_stretch) {
    c = clamp((c - u_points.x) / max(u_points.z - u_points.x, 1e-6), 0.0, 1.0);
    c = vec3(mtf(u_points.y, c.r), mtf(u_points.y, c.g), mtf(u_points.y, c.b));
  }
  if (u_night) {
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = vec3(l, 0.0, 0.0);
  }
  outColor = vec4(c, 1.0);
}`;

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

/** A WebGL2 renderer on `canvas`, or null when WebGL2 is unavailable there. */
export function createWebGL2Renderer(canvas: HTMLCanvasElement, options: RendererOptions = {}): ImageRenderer | null {
  let gl: WebGL2RenderingContext | null;
  try {
    gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
    });
  } catch {
    gl = null;
  }
  if (!gl) return null;
  const ctx = gl;

  const vs = compile(ctx, ctx.VERTEX_SHADER, VERTEX);
  const fs = compile(ctx, ctx.FRAGMENT_SHADER, FRAGMENT);
  const program = ctx.createProgram();
  if (!vs || !fs || !program) return null;
  ctx.attachShader(program, vs);
  ctx.attachShader(program, fs);
  ctx.linkProgram(program);
  if (!ctx.getProgramParameter(program, ctx.LINK_STATUS)) return null;

  const vao = ctx.createVertexArray();
  const buffer = ctx.createBuffer();
  const texture = ctx.createTexture();
  const framebuffer = ctx.createFramebuffer();
  if (!vao || !buffer || !texture || !framebuffer) return null;
  ctx.bindVertexArray(vao);
  ctx.bindBuffer(ctx.ARRAY_BUFFER, buffer);
  ctx.bufferData(ctx.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), ctx.STATIC_DRAW);
  const aPos = ctx.getAttribLocation(program, "a_pos");
  ctx.enableVertexAttribArray(aPos);
  ctx.vertexAttribPointer(aPos, 2, ctx.FLOAT, false, 0, 0);
  ctx.bindVertexArray(null);

  ctx.bindTexture(ctx.TEXTURE_2D, texture);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_S, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_WRAP_T, ctx.CLAMP_TO_EDGE);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, ctx.LINEAR);
  ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MAG_FILTER, ctx.LINEAR);

  const uRect = ctx.getUniformLocation(program, "u_rect");
  const uTex = ctx.getUniformLocation(program, "u_tex");
  const uStretch = ctx.getUniformLocation(program, "u_stretch");
  const uPoints = ctx.getUniformLocation(program, "u_points");
  const uNight = ctx.getUniformLocation(program, "u_night");

  let texWidth = 0;
  let texHeight = 0;
  let has = false;
  let lost = false;
  let filter: number = ctx.LINEAR;
  const pixel = new Uint8Array(4);

  const onLost = (event: Event) => {
    event.preventDefault();
    if (lost) return;
    lost = true;
    options.onContextLost?.();
  };
  canvas.addEventListener("webglcontextlost", onLost);

  return {
    kind: "webgl2",
    supportsStretch: true,
    upload(source: FrameSource, width: number, height: number) {
      if (lost || ctx.isContextLost()) return;
      ctx.bindTexture(ctx.TEXTURE_2D, texture);
      ctx.pixelStorei(ctx.UNPACK_FLIP_Y_WEBGL, false);
      ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      if (width !== texWidth || height !== texHeight) {
        ctx.texImage2D(ctx.TEXTURE_2D, 0, ctx.RGBA8, width, height, 0, ctx.RGBA, ctx.UNSIGNED_BYTE, null);
        texWidth = width;
        texHeight = height;
      }
      ctx.texSubImage2D(ctx.TEXTURE_2D, 0, 0, 0, width, height, ctx.RGBA, ctx.UNSIGNED_BYTE, source as TexImageSource);
      has = true;
    },
    clear() {
      has = false;
    },
    resize(width: number, height: number) {
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
    },
    draw(params: DrawParams) {
      if (lost || ctx.isContextLost()) return;
      const w = canvas.width;
      const h = canvas.height;
      const [r, g, b] = parseHexColour(params.background);
      ctx.viewport(0, 0, w, h);
      ctx.clearColor(r, g, b, 1);
      ctx.clear(ctx.COLOR_BUFFER_BIT);
      if (!has || w === 0 || h === 0) return;
      const x0 = params.offsetX;
      const y0 = params.offsetY;
      const x1 = x0 + texWidth * params.scale;
      const y1 = y0 + texHeight * params.scale;
      ctx.useProgram(program);
      ctx.bindVertexArray(vao);
      ctx.activeTexture(ctx.TEXTURE0);
      ctx.bindTexture(ctx.TEXTURE_2D, texture);
      const wanted = params.nearest ? ctx.NEAREST : ctx.LINEAR;
      if (wanted !== filter) {
        ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MIN_FILTER, wanted);
        ctx.texParameteri(ctx.TEXTURE_2D, ctx.TEXTURE_MAG_FILTER, wanted);
        filter = wanted;
      }
      ctx.uniform1i(uTex, 0);
      ctx.uniform4f(uRect, (x0 / w) * 2 - 1, 1 - (y0 / h) * 2, (x1 / w) * 2 - 1, 1 - (y1 / h) * 2);
      ctx.uniform1i(uStretch, params.stretch ? 1 : 0);
      ctx.uniform3f(uPoints, params.stretch?.black ?? 0, params.stretch?.mid ?? 0.5, params.stretch?.white ?? 1);
      ctx.uniform1i(uNight, params.night ? 1 : 0);
      ctx.drawArrays(ctx.TRIANGLE_STRIP, 0, 4);
      ctx.bindVertexArray(null);
    },
    readPixel(x: number, y: number) {
      if (!has || lost || ctx.isContextLost()) return null;
      const ix = Math.floor(x);
      const iy = Math.floor(y);
      if (ix < 0 || iy < 0 || ix >= texWidth || iy >= texHeight) return null;
      // Texel row 0 is the frame's top row (no flip on upload).
      ctx.bindFramebuffer(ctx.FRAMEBUFFER, framebuffer);
      ctx.framebufferTexture2D(ctx.FRAMEBUFFER, ctx.COLOR_ATTACHMENT0, ctx.TEXTURE_2D, texture, 0);
      ctx.readPixels(ix, iy, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, pixel);
      ctx.bindFramebuffer(ctx.FRAMEBUFFER, null);
      return [pixel[0], pixel[1], pixel[2]];
    },
    hasFrame: () => has,
    dispose() {
      canvas.removeEventListener("webglcontextlost", onLost);
      if (ctx.isContextLost()) return;
      ctx.deleteTexture(texture);
      ctx.deleteFramebuffer(framebuffer);
      ctx.deleteBuffer(buffer);
      ctx.deleteVertexArray(vao);
      ctx.deleteProgram(program);
      ctx.deleteShader(vs);
      ctx.deleteShader(fs);
    },
  };
}
