/*
 * One-line text for whatever a boundary caught (redesign plan D22, 7.2).
 */

/** A readable one-line description of a thrown value: "TypeError: x", a string as is, else JSON. */
export function describeError(error: unknown): string {
  if (error instanceof Error) return error.message ? `${error.name}: ${error.message}` : error.name;
  if (typeof error === "string") return error;
  try {
    return JSON.stringify(error) ?? String(error);
  } catch {
    return String(error);
  }
}
