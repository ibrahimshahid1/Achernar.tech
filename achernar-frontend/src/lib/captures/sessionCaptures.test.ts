import { describe, expect, it } from "vitest";
import type { CaptureResult } from "../../api/achernar";
import { createSessionCapturesStore, loadSessionCaptures, SESSION_CAPTURES_KEY, SESSION_CAPTURES_MAX } from "./sessionCaptures";

function memory() {
  const data: Record<string, string> = {};
  return { data, getItem: (k: string) => data[k] ?? null, setItem: (k: string, v: string) => { data[k] = v; } };
}

const result = (id: string) => ({ id, status: "committed", assets: [] }) as unknown as CaptureResult;

describe("session captures", () => {
  it("keeps the newest 50, newest first, and replaces a re-recorded id", () => {
    const storage = memory();
    const store = createSessionCapturesStore(storage);
    for (let i = 0; i < SESSION_CAPTURES_MAX + 5; i++) store.getState().record(result(`c${i}`), i, 1);
    store.getState().record(result("c54"), 100, 2);
    const captures = store.getState().captures;
    expect(captures).toHaveLength(SESSION_CAPTURES_MAX);
    expect(captures[0]).toMatchObject({ id: "c54", at: 100, requestedExposure: 2 });
    expect(captures.filter((c) => c.id === "c54")).toHaveLength(1);
    expect(loadSessionCaptures(storage)).toHaveLength(SESSION_CAPTURES_MAX);
  });

  it("ignores unreadable storage", () => {
    const storage = memory();
    storage.data[SESSION_CAPTURES_KEY] = "{not json";
    expect(loadSessionCaptures(storage)).toEqual([]);
    storage.data[SESSION_CAPTURES_KEY] = JSON.stringify([{ id: 3 }, { id: "ok", at: 1, result: {} }]);
    expect(loadSessionCaptures(storage).map((c) => c.id)).toEqual(["ok"]);
  });
});
