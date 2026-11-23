/**
 * Client for ml/coc/review_server.py. Refusals carry the server's message
 * verbatim; a network failure is reported as "unreachable".
 */
import { bytesToBase64, decodeGrayPng, encodeGrayPng } from "./png";
import { firstInvalid, MASK_VALUES, REGION_VALUES, type Layer } from "./layers";

export type SampleState = "remaining" | "reviewed" | "rejected";

export interface SampleSummary {
  sample_id: string;
  filename: string;
  width: number;
  height: number;
  lens_model: string | null;
  focal_length_mm: number | null;
  exposure_seconds: string | null;
  iso: string | null;
  state: SampleState;
  /** For sealed records: do the files still match the sealed hashes? */
  sealed_files_intact: boolean | null;
  review: { approved: boolean; disposition: string | null; reviewed_by: string | null; reason: string | null };
  progress: { labelled_pixels: number | null; region_pixels: number | null };
}

export interface SamplesResponse {
  packet: { root: string; schema_version: string; record_count: number; ontology: Record<string, string> };
  counts: Partial<Record<SampleState, number>>;
  samples: SampleSummary[];
}

export interface Attestation {
  reviewed_by: string;
  attest_independent_roi: boolean;
  attest_blinded: boolean;
}

export type VerifyResult =
  | { ok: true; status: string; records: number; roles: Record<string, number> }
  | { ok: false; error: string };

export type ApiErrorKind = "unreachable" | "refused" | "invalid";

export class ReviewApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;

  constructor(kind: ApiErrorKind, message: string, status: number | null = null) {
    super(message);
    this.name = "ReviewApiError";
    this.kind = kind;
    this.status = status;
  }
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

const LAYER_VALUES: Record<Layer, readonly number[]> = { mask: MASK_VALUES, region: REGION_VALUES };

export function createReviewApi(base: string, fetchImpl: Fetch = (input, init) => fetch(input, init)) {
  async function request(path: string, init: RequestInit = {}): Promise<Response> {
    let response: Response;
    try {
      response = await fetchImpl(`${base}${path}`, { cache: "no-store", ...init });
    } catch (error) {
      throw new ReviewApiError("unreachable", `Could not reach the review API at ${base} (${errorMessage(error)})`);
    }
    if (!response.ok) {
      const text = await response.text().catch(() => "");
      let message = text.trim();
      try {
        const body: unknown = JSON.parse(text);
        if (body && typeof body === "object" && typeof (body as { error?: unknown }).error === "string") {
          message = (body as { error: string }).error;
        }
      } catch {
        // Not JSON: show the body text as sent.
      }
      throw new ReviewApiError("refused", message || `HTTP ${response.status} ${response.statusText}`, response.status);
    }
    return response;
  }

  async function json<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await request(path, init);
    try {
      return (await response.json()) as T;
    } catch (error) {
      throw new ReviewApiError("invalid", `The review API sent a response that is not JSON (${errorMessage(error)})`);
    }
  }

  function sendJson<T>(method: string, path: string, body: unknown): Promise<T> {
    return json<T>(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  }

  const sample = (id: string) => `/api/samples/${encodeURIComponent(id)}`;

  return {
    base,
    listSamples: () => json<SamplesResponse>("/api/samples"),

    async image(id: string): Promise<Blob> {
      return (await request(`${sample(id)}/image`, { cache: "no-cache" })).blob();
    },

    /** One layer as exact integers, checked against the record's native size and ontology. */
    async layer(id: string, layer: Layer, width: number, height: number): Promise<Uint8Array> {
      const bytes = new Uint8Array(await (await request(`${sample(id)}/${layer}`)).arrayBuffer());
      let decoded;
      try {
        decoded = await decodeGrayPng(bytes);
      } catch (error) {
        throw new ReviewApiError("invalid", `The ${layer} PNG could not be read: ${errorMessage(error)}`);
      }
      if (decoded.width !== width || decoded.height !== height) {
        throw new ReviewApiError("invalid", `The ${layer} is ${decoded.width}x${decoded.height}; the record's native size is ${width}x${height}`);
      }
      const bad = firstInvalid(decoded.pixels, LAYER_VALUES[layer]);
      if (bad >= 0) {
        throw new ReviewApiError("invalid", `The ${layer} holds value ${decoded.pixels[bad]} at pixel ${bad}, outside its ontology`);
      }
      return decoded.pixels;
    },

    async saveLabels(id: string, width: number, height: number, mask: Uint8Array, region: Uint8Array): Promise<SampleSummary> {
      const [maskPng, regionPng] = await Promise.all([encodeGrayPng(width, height, mask), encodeGrayPng(width, height, region)]);
      return sendJson<SampleSummary>("PUT", `${sample(id)}/labels`, {
        mask_png: bytesToBase64(maskPng), region_png: bytesToBase64(regionPng),
      });
    },

    seal: (id: string, attestation: Attestation) => sendJson<SampleSummary>("POST", `${sample(id)}/seal`, attestation),

    reject: (id: string, attestation: Attestation, reason: string) =>
      sendJson<SampleSummary>("POST", `${sample(id)}/reject`, { ...attestation, reason }),

    verify: () => json<VerifyResult>("/api/verify"),
  };
}

export type ReviewApi = ReturnType<typeof createReviewApi>;
