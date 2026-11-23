/** Where the local review API lives and how to start it. */

export const DEFAULT_REVIEW_URL = "http://127.0.0.1:8766";
export const PACKET_DIR = "docs/coc-domain-transfer-2026-10-20/review-packet";

/** VITE_COC_REVIEW_URL, trimmed, without trailing slashes; the default when unset. */
export function reviewApiBase(raw: unknown): string {
  const value = typeof raw === "string" ? raw.trim().replace(/\/+$/, "") : "";
  return value || DEFAULT_REVIEW_URL;
}

/** The exact command that starts the API for this base URL, run from the repository root. */
export function startCommand(base: string): string {
  let port = "8766";
  try {
    const url = new URL(base);
    port = url.port || (url.protocol === "https:" ? "443" : "80");
  } catch {
    // Keep the default port for an unparseable base; the page shows the base verbatim.
  }
  return `python -m ml.coc.review_server --root ${PACKET_DIR} --port ${port}`;
}

export const REVIEW_API_BASE = reviewApiBase(import.meta.env.VITE_COC_REVIEW_URL);
