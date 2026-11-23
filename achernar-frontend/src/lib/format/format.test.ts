import { describe, expect, it } from "vitest";
import {
  asMeasurement,
  fixed,
  formatAge,
  formatAgo,
  formatAngle,
  formatArcsec,
  formatBinning,
  formatClock,
  formatDec,
  formatEstimatedProgress,
  formatExposure,
  formatFrameSet,
  formatNumber,
  formatPercent,
  formatPixels,
  formatQuantity,
  formatRA,
  formatSteps,
  formatTemperature,
  formatTimestamp,
  isDisplayable,
  orNoData,
  parseNumberInput,
  roundTo,
  unitTakesSpace,
  withUnit,
} from "@/lib/format";

// Spelled out so a test failure shows which space is wrong.
const NNBSP = "\u202F"; // narrow no-break space: proportional text
const NBSP = "\u00A0"; // mono text (JetBrains Mono has no thin spaces)
const MINUS = "\u2212";
const DASH = "—";

describe("unknown and placeholder values", () => {
  it("renders null, undefined, NaN and infinities as the em dash, never 0", () => {
    for (const v of [null, undefined, Number.NaN, Infinity, -Infinity]) {
      expect(formatNumber(v)).toBe(DASH);
      expect(formatQuantity(v, "px")).toBe(DASH);
      expect(formatAge(v)).toBe(DASH);
      expect(formatAgo(v)).toBe(DASH);
      expect(formatClock(v)).toBe(DASH);
      expect(formatTimestamp(v)).toBe(DASH);
      expect(formatRA(v)).toBe(DASH);
      expect(formatDec(v)).toBe(DASH);
      expect(formatTemperature(v)).toBe(DASH);
    }
  });

  it("drops a daemon placeholder 0 that has no evidence behind it", () => {
    expect(asMeasurement(0, false)).toBeNull();
    expect(formatNumber(asMeasurement(0, false))).toBe(DASH);
    expect(formatQuantity(asMeasurement(0, false), "ADU")).toBe(DASH);
  });

  it("keeps a real 0 when the producing stage ran", () => {
    expect(asMeasurement(0, true)).toBe(0);
    expect(formatNumber(asMeasurement(0, true))).toBe("0");
  });

  it("drops non-finite values even with evidence", () => {
    expect(asMeasurement(Number.NaN, true)).toBeNull();
    expect(asMeasurement(undefined, true)).toBeNull();
  });

  it("isDisplayable accepts only finite numbers", () => {
    expect(isDisplayable(0)).toBe(true);
    expect(isDisplayable(-1.5)).toBe(true);
    expect(isDisplayable("1")).toBe(false);
    expect(isDisplayable(null)).toBe(false);
    expect(isDisplayable(Number.NaN)).toBe(false);
  });

  it("orNoData maps empty text to the dash", () => {
    expect(orNoData(null)).toBe(DASH);
    expect(orNoData("")).toBe(DASH);
    expect(orNoData("2.84 px")).toBe("2.84 px");
  });
});

describe("formatNumber", () => {
  it("uses fixed decimals", () => {
    expect(formatNumber(2.8412, { decimals: 2 })).toBe("2.84");
    expect(formatNumber(3, { decimals: 1 })).toBe("3.0");
    expect(formatNumber(2.5)).toBe("3");
  });

  it("uses the U+2212 minus, never a hyphen", () => {
    expect(formatNumber(-12.4, { decimals: 1 })).toBe(`${MINUS}12.4`);
    expect(formatNumber(-12.4, { decimals: 1 })).not.toContain("-");
  });

  it("never prints a negative zero", () => {
    expect(formatNumber(-0.04, { decimals: 1 })).toBe("0.0");
    expect(formatNumber(-0)).toBe("0");
  });

  it("signs positives on request and leaves zero unsigned", () => {
    expect(formatNumber(1.5, { decimals: 1, signed: true })).toBe("+1.5");
    expect(formatNumber(-1.5, { decimals: 1, signed: true })).toBe(`${MINUS}1.5`);
    expect(formatNumber(0, { decimals: 1, signed: true })).toBe("0.0");
  });

  it("groups digits only at five or more, with a thin no-break space", () => {
    expect(formatNumber(4500)).toBe("4500");
    expect(formatNumber(12450)).toBe(`12${NNBSP}450`);
    expect(formatNumber(1234567)).toBe(`1${NNBSP}234${NNBSP}567`);
    expect(formatNumber(-123456)).toBe(`${MINUS}123${NNBSP}456`);
    expect(formatNumber(0.000032, { decimals: 6 })).toBe(`0.000${NNBSP}032`);
    expect(formatNumber(1.2345, { decimals: 4 })).toBe("1.2345");
  });

  it("uses U+00A0 for groups in mono text", () => {
    expect(formatNumber(12450, { mono: true })).toBe(`12${NBSP}450`);
  });

  it("can turn grouping off", () => {
    expect(formatNumber(12450, { group: false })).toBe("12450");
  });

  it("fixed() builds a Formatter that follows the mono context", () => {
    const f = fixed(0);
    expect(f(12450)).toBe(`12${NNBSP}450`);
    expect(f(12450, { mono: true })).toBe(`12${NBSP}450`);
    expect(fixed(2)(2.841)).toBe("2.84");
  });

  it("roundTo rounds to a number of places", () => {
    expect(roundTo(2.846, 2)).toBe(2.85);
    expect(roundTo(12.5, 0)).toBe(13);
  });
});

describe("parseNumberInput", () => {
  it("parses plain, signed and decimal input", () => {
    expect(parseNumberInput("42")).toBe(42);
    expect(parseNumberInput(" -12.5 ")).toBe(-12.5);
    expect(parseNumberInput("+3")).toBe(3);
    expect(parseNumberInput(".5")).toBe(0.5);
    expect(parseNumberInput("1.")).toBe(1);
    expect(parseNumberInput("1e3")).toBe(1000);
  });

  it("accepts the U+2212 minus and digit-group spaces", () => {
    expect(parseNumberInput(`${MINUS}12.4`)).toBe(-12.4);
    expect(parseNumberInput(`12${NNBSP}450`)).toBe(12450);
    expect(parseNumberInput(`12${NBSP}450`)).toBe(12450);
    expect(parseNumberInput("12 450")).toBe(12450);
  });

  it("reads a lone comma as a decimal comma, and commas beside a point as grouping", () => {
    expect(parseNumberInput("2,5")).toBe(2.5);
    expect(parseNumberInput("1,234.5")).toBe(1234.5);
    expect(parseNumberInput("1,2,3")).toBeNull();
  });

  it("rejects text that is not a number", () => {
    for (const s of ["", "  ", "-", ".", "abc", "1.2.3", "12px", "0x10", "Infinity"]) {
      expect(parseNumberInput(s)).toBeNull();
    }
  });
});

describe("units (NIST SP 811 §7.2)", () => {
  it("puts a space before unit symbols, but not before ° ′ ″", () => {
    expect(unitTakesSpace("px")).toBe(true);
    expect(unitTakesSpace("°C")).toBe(true);
    expect(unitTakesSpace("%")).toBe(true);
    expect(unitTakesSpace("°")).toBe(false);
    expect(unitTakesSpace("″")).toBe(false);
    expect(unitTakesSpace("′")).toBe(false);
  });

  it("formats the plan 3.7 examples", () => {
    expect(formatPixels(2.84)).toBe(`2.84${NNBSP}px`);
    expect(formatArcsec(3.12)).toBe("3.12″");
    expect(formatTemperature(-12.4)).toBe(`${MINUS}12.4${NNBSP}°C`);
    expect(formatAngle(45.2)).toBe("45.2°");
    expect(formatSteps(12450)).toBe(`12${NNBSP}450${NNBSP}steps`);
    expect(formatPercent(25)).toBe(`25${NNBSP}%`);
    expect(formatBinning(2)).toBe("2×2");
    expect(formatBinning(2, 1)).toBe("2×1");
  });

  it("uses U+00A0 between number and unit in mono text", () => {
    expect(formatPixels(2.84, { mono: true })).toBe(`2.84${NBSP}px`);
    expect(formatSteps(12450, { mono: true })).toBe(`12${NBSP}450${NBSP}steps`);
  });

  it("withUnit appends to formatted digits and leaves the dash alone", () => {
    expect(withUnit("2.84", "px")).toBe(`2.84${NNBSP}px`);
    expect(withUnit("45.2", "°")).toBe("45.2°");
    expect(withUnit(DASH, "px")).toBe(DASH);
    expect(withUnit("12", undefined)).toBe("12");
  });

  it("formats exposures: numbers in shortest form, shutter labels as given", () => {
    expect(formatExposure(120)).toBe(`120${NNBSP}s`);
    expect(formatExposure(0.5)).toBe(`0.5${NNBSP}s`);
    expect(formatExposure(2.5, { decimals: 2 })).toBe(`2.50${NNBSP}s`);
    expect(formatExposure("1/250")).toBe(`1/250${NNBSP}s`);
    expect(formatExposure("30")).toBe(`30${NNBSP}s`);
    expect(formatExposure("bulb")).toBe("bulb");
    expect(formatExposure("")).toBe(DASH);
  });

  it("formats frame sets with U+00D7", () => {
    expect(formatFrameSet(30, 180)).toBe(`30${NBSP}×${NBSP}180${NNBSP}s`);
    expect(formatFrameSet(null, 180)).toBe(DASH);
  });

  it("prefixes estimates", () => {
    expect(formatEstimatedProgress(42.7, 120)).toBe(`est. 42 of 120${NNBSP}s`);
    expect(formatEstimatedProgress(null, 120)).toBe(DASH);
  });
});

describe("sexagesimal", () => {
  it("formats RA zero-padded, as HHh MMm SS.Ss", () => {
    expect(formatRA(5.5755)).toBe(`05h${NBSP}34m${NBSP}31.8s`);
    expect(formatRA(0)).toBe(`00h${NBSP}00m${NBSP}00.0s`);
  });

  it("carries a rounded 60 s into the minute", () => {
    // 1h 59m 59.96s rounds to 2h 00m 00.0s, never "59m 60.0s".
    expect(formatRA(1 + 59 / 60 + 59.96 / 3600)).toBe(`02h${NBSP}00m${NBSP}00.0s`);
  });

  it("wraps RA into [0, 24)", () => {
    expect(formatRA(25)).toBe(`01h${NBSP}00m${NBSP}00.0s`);
    expect(formatRA(-1)).toBe(`23h${NBSP}00m${NBSP}00.0s`);
  });

  it("always signs Dec, with U+2212 for south", () => {
    expect(formatDec(22 + 52 / 3600)).toBe(`+22°${NBSP}00′${NBSP}52″`);
    expect(formatDec(-5.5)).toBe(`${MINUS}05°${NBSP}30′${NBSP}00″`);
    expect(formatDec(0)).toBe(`+00°${NBSP}00′${NBSP}00″`);
    // A value that rounds to zero is not "−00° 00′ 00″".
    expect(formatDec(-0.00001)).toBe(`+00°${NBSP}00′${NBSP}00″`);
  });
});

describe("ages and durations", () => {
  it("keeps one decimal below a second, flooring", () => {
    expect(formatAge(400)).toBe(`0.4${NNBSP}s`);
    expect(formatAge(649)).toBe(`0.6${NNBSP}s`);
    expect(formatAge(0)).toBe(`0.0${NNBSP}s`);
  });

  it("floors whole seconds below a minute", () => {
    expect(formatAge(6_000)).toBe(`6${NNBSP}s`);
    expect(formatAge(6_999)).toBe(`6${NNBSP}s`);
    expect(formatAge(59_999)).toBe(`59${NNBSP}s`);
  });

  it("keeps the two largest units", () => {
    expect(formatAge(65_000)).toBe(`1${NNBSP}min${NBSP}5${NNBSP}s`);
    expect(formatAge(120_000)).toBe(`2${NNBSP}min`);
    expect(formatAge(12 * 60_000 + 3_000)).toBe(`12${NNBSP}min`);
    expect(formatAge(83 * 60_000)).toBe(`1${NNBSP}h${NBSP}23${NNBSP}min`);
    expect(formatAge(2 * 86_400_000 + 3 * 3_600_000)).toBe(`2${NNBSP}d${NBSP}3${NNBSP}h`);
  });

  it("clamps a negative age (source clock ahead) to zero", () => {
    expect(formatAge(-2_000)).toBe(`0.0${NNBSP}s`);
  });

  it("uses U+00A0 in mono text", () => {
    expect(formatAge(6_000, { mono: true })).toBe(`6${NBSP}s`);
  });

  it("formatAgo adds 'ago'", () => {
    expect(formatAgo(6_000)).toBe(`6${NNBSP}s ago`);
  });

  it("formats elapsed clocks", () => {
    expect(formatClock(12_000)).toBe("00:12");
    expect(formatClock(134_000)).toBe("02:14");
    expect(formatClock(3_723_000)).toBe("01:02:03");
  });
});

describe("timestamps", () => {
  const t = Date.UTC(2026, 9, 15, 3, 42, 10);

  it("formats UTC as an ISO date, 24 h, with the zone", () => {
    expect(formatTimestamp(t)).toBe("2026-10-15 03:42:10 UTC");
  });

  it("formats local time with an explicit offset", () => {
    const d = new Date(t);
    const offset = -d.getTimezoneOffset();
    const pad = (n: number) => String(n).padStart(2, "0");
    const sign = offset < 0 ? MINUS : "+";
    const zone = `UTC${sign}${pad(Math.floor(Math.abs(offset) / 60))}:${pad(Math.abs(offset) % 60)}`;
    const expected = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())} ${zone}`;
    expect(formatTimestamp(t, "local")).toBe(expected);
  });
});
