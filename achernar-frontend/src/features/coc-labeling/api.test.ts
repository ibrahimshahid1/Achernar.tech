import { describe, expect, it } from "vitest";
import { createReviewApi, ReviewApiError } from "./api";
import { DEFAULT_REVIEW_URL, reviewApiBase, startCommand } from "./config";
import { decodeGrayPng, encodeGrayPng } from "./png";

type Call = { url: string; init?: RequestInit };

function fakeFetch(respond: (call: Call) => Response | Promise<Response>) {
  const calls: Call[] = [];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    return respond({ url, init });
  };
  return { calls, fetchImpl };
}

const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });

describe("review API client", () => {
  it("passes the server's refusal through verbatim", async () => {
    const message = "3 labelled mask pixels lie outside the usable-sky region (first at x=0, y=0).";
    const { fetchImpl } = fakeFetch(() => json({ error: message }, 400));
    const api = createReviewApi("http://127.0.0.1:8766", fetchImpl);
    const error = await api.seal("review-000-a", { reviewed_by: "A", attest_independent_roi: true, attest_blinded: true })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ReviewApiError);
    expect((error as ReviewApiError).message).toBe(message);
    expect((error as ReviewApiError)).toMatchObject({ kind: "refused", status: 400 });
  });

  it("keeps a non-JSON error body as sent", async () => {
    const { fetchImpl } = fakeFetch(() => new Response("Bad gateway", { status: 502 }));
    await expect(createReviewApi("http://x", fetchImpl).listSamples()).rejects.toThrow("Bad gateway");
  });

  it("reports a network failure as unreachable", async () => {
    const api = createReviewApi("http://127.0.0.1:8766", async () => {
      throw new TypeError("Failed to fetch");
    });
    const error = (await api.listSamples().catch((e: unknown) => e)) as ReviewApiError;
    expect(error.kind).toBe("unreachable");
    expect(error.message).toContain("http://127.0.0.1:8766");
    expect(error.message).toContain("Failed to fetch");
  });

  it("uploads both layers as exact grayscale PNGs in one request", async () => {
    const { calls, fetchImpl } = fakeFetch(() => json({ sample_id: "s" }));
    const api = createReviewApi("http://h", fetchImpl);
    const mask = Uint8Array.of(0, 1, 2, 255, 255, 255);
    const region = Uint8Array.of(255, 255, 255, 0, 0, 0);
    await api.saveLabels("review-001-b", 3, 2, mask, region);
    expect(calls[0].url).toBe("http://h/api/samples/review-001-b/labels");
    expect(calls[0].init?.method).toBe("PUT");
    const body = JSON.parse(String(calls[0].init?.body)) as { mask_png: string; region_png: string };
    const decode = async (b64: string) => (await decodeGrayPng(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)))).pixels;
    expect(Array.from(await decode(body.mask_png))).toEqual(Array.from(mask));
    expect(Array.from(await decode(body.region_png))).toEqual(Array.from(region));
  });

  it("checks a downloaded layer's size and ontology", async () => {
    const png = await encodeGrayPng(2, 2, Uint8Array.of(0, 3, 255, 255));
    const { fetchImpl } = fakeFetch(() => new Response(png.slice(), { status: 200 }));
    const api = createReviewApi("http://h", fetchImpl);
    await expect(api.layer("s", "mask", 3, 2)).rejects.toThrow(/2x2; the record's native size is 3x2/);
    await expect(api.layer("s", "mask", 2, 2)).rejects.toThrow(/value 3 at pixel 1/);
    await expect(api.layer("s", "region", 2, 2)).rejects.toThrow(/value 3/);
  });

  it("escapes sample IDs in paths and sends attestations as literal booleans", async () => {
    const { calls, fetchImpl } = fakeFetch(() => json({}));
    const api = createReviewApi("http://h", fetchImpl);
    await api.reject("a/b", { reviewed_by: "R", attest_independent_roi: true, attest_blinded: false }, "Lens cap");
    expect(calls[0].url).toBe("http://h/api/samples/a%2Fb/reject");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({
      reviewed_by: "R", attest_independent_roi: true, attest_blinded: false, reason: "Lens cap",
    });
  });
});

describe("config", () => {
  it("defaults the base URL and trims trailing slashes", () => {
    expect(reviewApiBase(undefined)).toBe(DEFAULT_REVIEW_URL);
    expect(reviewApiBase("  ")).toBe(DEFAULT_REVIEW_URL);
    expect(reviewApiBase("http://127.0.0.1:9000//")).toBe("http://127.0.0.1:9000");
  });

  it("builds the exact start command for the configured port", () => {
    expect(startCommand(DEFAULT_REVIEW_URL)).toBe(
      "python -m ml.coc.review_server --root docs/coc-domain-transfer-2026-10-20/review-packet --port 8766");
    expect(startCommand("http://localhost:9100")).toMatch(/--port 9100$/);
  });
});
