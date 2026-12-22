import { env } from "@/env";
import { deploymentProfile } from "@/lib/deploymentProfile";

type RecordValue = Record<string, unknown>;
type Decode<T> = (value: unknown) => T;

export interface ArchivePage<T> {
  items: T[];
  cursor: string | null;
}

export type FrameScope =
  | { scope: "all" | "unassigned" }
  | { scope: "session"; sessionId: string };

export interface ArchiveSession {
  id: string;
  name: string | null;
  target: string | null;
  startedAt: string | null;
  endedAt: string | null;
  rig: string | null;
  status: string | null;
  frameCount: number | null;
}

export interface ArchiveFrame {
  id: string;
  captureId: string | null;
  sessionId: string | null;
  sessionAvailable: boolean;
  thumbnailAvailable: boolean;
  rig: string | null;
  night: string | null;
  camera: string | null;
  kind: string | null;
  capturedAt: string | null;
  width: number | null;
  height: number | null;
  exposure: number | null;
  iso: number | null;
  gain: number | null;
  filter: string | null;
  temperature: number | null;
  hfr: number | null;
  fwhm: number | null;
  starCount: number | null;
}

export interface ArchiveAsset {
  id: string;
  role: string;
  variant: number;
  mediaType: string | null;
  bytes: number | null;
  width: number | null;
  height: number | null;
  bitDepth: number | null;
  createdAt: string | null;
}

const PAGE_SIZE = 50;
const ID_MAX_BYTES = 512;

export class ArchiveError extends Error {
  readonly kind: "unsupported" | "unreachable" | "invalid";

  constructor(kind: "unsupported" | "unreachable" | "invalid") {
    super("Archive unavailable");
    this.kind = kind;
  }
}

/** Library can only use the direct archive on this page's configured rig. */
export function directArchiveBase(): string | null {
  if (!deploymentProfile().directDaemonAllowed) return null;
  try {
    const url = new URL(env.daemonApiBase, window.location.href);
    if (
      !["https:", "http:"].includes(url.protocol) ||
      url.username || url.password || url.search || url.hash
    ) return null;
    return url.href.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

function object(value: unknown): RecordValue {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new ArchiveError("invalid");
  }
  return value as RecordValue;
}

function identifier(value: unknown): string {
  if (
    typeof value !== "string" || value.length === 0 ||
    /\p{Cc}/u.test(value) || new TextEncoder().encode(value).length > ID_MAX_BYTES
  ) throw new ArchiveError("invalid");
  return value;
}

function frameSegment(value: string): string {
  const id = identifier(value);
  if (id === "." || id === ".." || /[\\/]/.test(id)) throw new ArchiveError("invalid");
  return encodeURIComponent(id);
}

function text(value: unknown): string | null {
  if (value == null) return null;
  if (typeof value !== "string") throw new ArchiveError("invalid");
  return value.trim() || null;
}

function time(value: unknown): string | null {
  const timestamp = text(value);
  if (timestamp !== null && !Number.isFinite(Date.parse(timestamp))) throw new ArchiveError("invalid");
  return timestamp;
}

function requiredTime(value: unknown): string {
  const timestamp = time(value);
  if (timestamp === null) throw new ArchiveError("invalid");
  return timestamp;
}

function number(value: unknown): number | null {
  if (value == null) return null;
  if (typeof value !== "number" || !Number.isFinite(value)) throw new ArchiveError("invalid");
  return value;
}

function flag(value: unknown): boolean {
  if (typeof value !== "boolean") throw new ArchiveError("invalid");
  return value;
}

function count(value: unknown): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new ArchiveError("invalid");
  }
  return value;
}

export function decodeArchiveCapabilities(value: unknown): void {
  const caps = object(value);
  if (
    caps.schema_version !== 1 || caps.read_only !== true ||
    caps.sessions !== true || caps.frames !== true ||
    caps.assets !== true || caps.thumbnails !== true ||
    caps.review_persistence !== false || caps.session_lifecycle !== false
  ) throw new ArchiveError("unsupported");
}

function decodePage<T extends { id: string }>(value: unknown, decode: Decode<T>): ArchivePage<T> {
  const page = object(value);
  if (!Array.isArray(page.items) || page.items.length > 100) throw new ArchiveError("invalid");
  const cursor = page.next_cursor;
  if (cursor !== null && (typeof cursor !== "string" || cursor.length === 0 || cursor.length > 2048)) {
    throw new ArchiveError("invalid");
  }
  const items = page.items.map(decode);
  if (new Set(items.map((item) => item.id)).size !== items.length) throw new ArchiveError("invalid");
  return { items, cursor };
}

export function decodeSessions(value: unknown): ArchivePage<ArchiveSession> {
  return decodePage(value, (item) => {
    const row = object(item);
    return {
      id: identifier(row.id),
      name: text(row.name),
      target: text(row.target_name),
      startedAt: requiredTime(row.started_at),
      endedAt: time(row.ended_at),
      rig: text(row.rig_id),
      status: text(row.status),
      frameCount: count(row.frame_count),
    };
  });
}

export function decodeFrames(value: unknown, scope: FrameScope): ArchivePage<ArchiveFrame> {
  return decodePage(value, (item) => {
    const row = object(item);
    const sessionAvailable = flag(row.session_available);
    const sessionId = row.session_id == null ? null : identifier(row.session_id);
    if (
      (sessionAvailable && sessionId === null) ||
      (scope.scope === "unassigned" && sessionAvailable) ||
      (scope.scope === "session" && (!sessionAvailable || sessionId !== scope.sessionId))
    ) throw new ArchiveError("invalid");
    return {
      id: identifier(row.id),
      captureId: identifier(row.capture_id),
      sessionId,
      sessionAvailable,
      thumbnailAvailable: flag(row.thumbnail_available),
      rig: text(row.rig_id),
      night: text(row.night_id),
      camera: text(row.camera_name),
      kind: text(row.capture_type),
      capturedAt: requiredTime(row.captured_at),
      width: number(row.width),
      height: number(row.height),
      exposure: number(row.exposure_s),
      iso: number(row.iso),
      gain: number(row.gain),
      filter: text(row.filter_name),
      temperature: number(row.temperature),
      hfr: number(row.hfr),
      fwhm: number(row.fwhm),
      starCount: number(row.star_count),
    };
  });
}

export function decodeAssets(value: unknown): ArchivePage<ArchiveAsset> {
  return decodePage(value, (item) => {
    const row = object(item);
    const role = text(row.role);
    if (!role) throw new ArchiveError("invalid");
    return {
      id: identifier(row.id),
      role,
      variant: count(row.variant),
      mediaType: text(row.media_type),
      bytes: count(row.byte_length),
      width: number(row.width),
      height: number(row.height),
      bitDepth: number(row.bit_depth),
      createdAt: requiredTime(row.created_at),
    };
  });
}

async function request(base: string, path: string, accept: string, signal: AbortSignal) {
  let response: Response;
  try {
    response = await fetch(`${base}/library/${path}`, {
      signal,
      headers: { Accept: accept },
      redirect: "error",
      cache: "no-store",
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new ArchiveError("unreachable");
  }
  if (!response.ok) {
    throw new ArchiveError([404, 405, 501].includes(response.status) ? "unsupported" : "unreachable");
  }
  if (response.headers.get("Content-Type")?.split(";")[0]?.trim().toLowerCase() !== accept) {
    throw new ArchiveError("invalid");
  }
  return response;
}

async function json(base: string, path: string, signal: AbortSignal): Promise<unknown> {
  const response = await request(base, path, "application/json", signal);
  try {
    return await response.json();
  } catch (error) {
    if (signal.aborted) throw error;
    throw new ArchiveError("invalid");
  }
}

function pageParams(cursor: string | null) {
  const params = new URLSearchParams({ limit: String(PAGE_SIZE) });
  if (cursor !== null) params.set("cursor", cursor);
  return params;
}

export async function readCapabilities(base: string, signal: AbortSignal) {
  decodeArchiveCapabilities(await json(base, "capabilities", signal));
  return true;
}

export async function readSessions(base: string, cursor: string | null, signal: AbortSignal) {
  return decodeSessions(await json(base, `sessions?${pageParams(cursor)}`, signal));
}

export async function readFrames(base: string, scope: FrameScope, cursor: string | null, signal: AbortSignal) {
  const params = pageParams(cursor);
  params.set("scope", scope.scope);
  if (scope.scope === "session") params.set("session_id", identifier(scope.sessionId));
  return decodeFrames(await json(base, `frames?${params}`, signal), scope);
}

export async function readAssets(base: string, frame: string, cursor: string | null, signal: AbortSignal) {
  return decodeAssets(await json(base, `frames/${frameSegment(frame)}/assets?${pageParams(cursor)}`, signal));
}

export async function readThumbnail(base: string, frame: string, signal: AbortSignal): Promise<Blob> {
  const response = await request(base, `frames/${frameSegment(frame)}/thumbnail`, "image/jpeg", signal);
  return response.blob();
}

export function nextCursor<T>(page: ArchivePage<T>, previous: Array<string | null>) {
  return previous.includes(page.cursor) ? undefined : page.cursor ?? undefined;
}

export function uniqueRows<T extends { id: string }>(pages: ArchivePage<T>[]): T[] {
  return [...new Map(pages.flatMap((page) => page.items.map((item) => [item.id, item] as const))).values()];
}
