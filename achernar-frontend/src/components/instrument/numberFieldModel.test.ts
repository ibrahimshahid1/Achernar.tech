import { describe, expect, it } from "vitest";
import { checkDraft, CLEAN, draftText, reduceDraft, stepDraft, type NumberConstraints } from "./numberFieldModel";

const exposure: NumberConstraints = { min: 0.001, max: 600, step: 1, precision: 3, unit: "s" };
const gain: NumberConstraints = { min: 100, max: 51200, step: 100, precision: 0 };

describe("checkDraft", () => {
  it("accepts an in-range number, rounded to the precision", () => {
    expect(checkDraft("45", exposure)).toEqual({ ok: true, value: 45 });
    expect(checkDraft("2.34567", exposure)).toEqual({ ok: true, value: 2.346 });
  });

  it("reports parse errors", () => {
    expect(checkDraft("", exposure)).toMatchObject({ ok: false, kind: "parse", error: "Enter a number" });
    expect(checkDraft("abc", exposure)).toMatchObject({ ok: false, kind: "parse" });
  });

  it("reports range errors with the bound and its unit", () => {
    expect(checkDraft("700", exposure)).toEqual({ ok: false, kind: "range", error: "Maximum is 600.000\u202Fs" });
    expect(checkDraft("0", exposure)).toEqual({ ok: false, kind: "range", error: "Minimum is 0.001\u202Fs" });
    expect(checkDraft("60000", gain)).toEqual({ ok: false, kind: "range", error: "Maximum is 51\u202F200" });
  });

  it("checks the range after rounding", () => {
    // 600.0004 rounds to 600.000 at precision 3, which is allowed.
    expect(checkDraft("600.0004", exposure)).toEqual({ ok: true, value: 600 });
  });
});

describe("draftText and stepDraft", () => {
  it("renders editable text: ASCII minus, no grouping, fixed decimals", () => {
    expect(draftText(-12.4, 1)).toBe("-12.4");
    expect(draftText(12450, 0)).toBe("12450");
    expect(draftText(null, 2)).toBe("");
  });

  it("steps from the draft, the value, then the minimum", () => {
    expect(stepDraft("800", 1, gain, 400)).toBe("900");
    expect(stepDraft("", 1, gain, 400)).toBe("500");
    expect(stepDraft("", 1, gain, null)).toBe("200");
  });

  it("clamps steps to the range", () => {
    expect(stepDraft("51200", 1, gain, null)).toBe("51200");
    expect(stepDraft("100", -1, gain, null)).toBe("100");
  });
});

describe("reduceDraft", () => {
  it("edits keep a draft; nothing is committed while typing", () => {
    const r = reduceDraft(CLEAN, { type: "edit", text: "45" }, 30, exposure);
    expect(r).toEqual({ state: { text: "45", error: null }, commit: null });
  });

  it("shows range errors while typing but not parse errors", () => {
    expect(reduceDraft(CLEAN, { type: "edit", text: "700" }, 30, exposure).state.error).toBe("Maximum is 600.000\u202Fs");
    expect(reduceDraft(CLEAN, { type: "edit", text: "-" }, 30, exposure).state.error).toBeNull();
  });

  it("commits a valid changed draft and returns to clean", () => {
    const r = reduceDraft({ text: "45", error: null }, { type: "commit" }, 30, exposure);
    expect(r).toEqual({ state: CLEAN, commit: 45 });
  });

  it("does not commit a draft equal to the current value", () => {
    const r = reduceDraft({ text: "30.000", error: null }, { type: "commit" }, 30, exposure);
    expect(r).toEqual({ state: CLEAN, commit: null });
  });

  it("commits when the current value is unknown", () => {
    expect(reduceDraft({ text: "5", error: null }, { type: "commit" }, null, exposure).commit).toBe(5);
  });

  it("keeps an invalid draft with its error instead of committing", () => {
    const parse = reduceDraft({ text: "-", error: null }, { type: "commit" }, 30, exposure);
    expect(parse).toEqual({ state: { text: "-", error: "Enter a number" }, commit: null });
    const range = reduceDraft({ text: "700", error: null }, { type: "commit" }, 30, exposure);
    expect(range.commit).toBeNull();
    expect(range.state.text).toBe("700");
  });

  it("ignores a commit while clean", () => {
    expect(reduceDraft(CLEAN, { type: "commit" }, 30, exposure)).toEqual({ state: CLEAN, commit: null });
  });

  it("reverts to clean", () => {
    expect(reduceDraft({ text: "700", error: "x" }, { type: "revert" }, 30, exposure)).toEqual({ state: CLEAN, commit: null });
  });

  it("steps into a draft without committing", () => {
    const r = reduceDraft(CLEAN, { type: "step", direction: 1 }, 800, gain);
    expect(r).toEqual({ state: { text: "900", error: null }, commit: null });
  });
});
