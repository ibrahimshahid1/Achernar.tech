import { describe, expect, it } from "vitest";
import {
  isElevated,
  isQualifier,
  isSeverity,
  isStatusLevel,
  LEVEL_LABEL,
  QUALIFIERS,
  rankOf,
  rollUp,
  SEVERITIES,
  SEVERITY_RANK,
} from "./vocabulary";

describe("status vocabulary (plan 4.2)", () => {
  it("ranks the seven severities 0 to 6 in plan order", () => {
    expect(SEVERITIES.map((s) => SEVERITY_RANK[s])).toEqual([0, 1, 2, 3, 4, 5, 6]);
  });

  it("ranks Stale as Caution and leaves the other qualifiers unranked", () => {
    expect(rankOf("stale")).toBe(SEVERITY_RANK.caution);
    expect(rankOf("unknown")).toBeNull();
    expect(rankOf("unsupported")).toBeNull();
    expect(rankOf("not-configured")).toBeNull();
  });

  it("classifies levels", () => {
    expect(isSeverity("normal")).toBe(true);
    expect(isSeverity("stale")).toBe(false);
    expect(isQualifier("stale")).toBe(true);
    expect(isStatusLevel("nominal")).toBe(false);
    expect(isStatusLevel(3)).toBe(false);
  });

  it("marks Caution and above, and Stale, as elevated (Night 600-weight labels)", () => {
    const elevated = [...SEVERITIES, ...QUALIFIERS].filter(isElevated);
    expect(elevated).toEqual(["caution", "serious", "critical", "stale"]);
  });

  it("has a display word for every level and never 'nominal'", () => {
    for (const level of [...SEVERITIES, ...QUALIFIERS]) expect(LEVEL_LABEL[level]).toBeTruthy();
    expect(Object.values(LEVEL_LABEL).map((w) => w.toLowerCase())).not.toContain("nominal");
  });
});

describe("rollUp (plan 4.7)", () => {
  it("returns the highest-ranked severity", () => {
    expect(rollUp(["standby", "normal", "active"])).toBe("active");
    expect(rollUp(["off", "critical", "normal"])).toBe("critical");
    expect(rollUp(["serious", "caution"])).toBe("serious");
  });

  it("counts Stale as Caution", () => {
    expect(rollUp(["normal", "stale"])).toBe("stale");
    expect(rollUp(["stale", "active"])).toBe("stale");
    expect(rollUp(["stale", "serious"])).toBe("serious");
  });

  it("prefers plain Caution over Stale on a tie, in any order", () => {
    expect(rollUp(["stale", "caution"])).toBe("caution");
    expect(rollUp(["caution", "stale"])).toBe("caution");
  });

  it("never lets Unknown, Unsupported or Not configured escalate", () => {
    expect(rollUp(["off", "unknown"])).toBe("off");
    expect(rollUp(["unsupported", "standby", "not-configured"])).toBe("standby");
  });

  it("falls back to the most informative qualifier when nothing is ranked", () => {
    expect(rollUp(["not-configured", "unsupported", "unknown"])).toBe("unknown");
    expect(rollUp(["not-configured", "unsupported"])).toBe("unsupported");
    expect(rollUp(["not-configured"])).toBe("not-configured");
  });

  it("skips null and undefined and returns null for an empty set", () => {
    expect(rollUp([])).toBeNull();
    expect(rollUp([null, undefined])).toBeNull();
    expect(rollUp([null, "normal", undefined])).toBe("normal");
  });

  it("accepts any iterable", () => {
    expect(rollUp(new Set(["normal", "caution"] as const))).toBe("caution");
  });
});
