import { describe, expect, it } from "vitest";
import { parseObservingSite } from "./observingSite";
import { modelTonight, moonNow, parseSkyTarget, targetAltitudes, TONIGHT_DAY, tonightStart } from "./tonightModel";

const GREENSBORO = { latitude: 36.073, longitude: -79.792, elevation: 250 };
const DEC_SOLSTICE = Date.UTC(2026, 11, 21, 23, 30);
const JUN_SOLSTICE = Date.UTC(2026, 5, 21, 23, 30);

describe("Tonight offline ephemeris", () => {
  it("starts at mean solar noon using the site longitude, including the early morning hours", () => {
    expect(tonightStart(Date.UTC(2026, 11, 22, 1), -75)).toBe(Date.UTC(2026, 11, 21, 17));
    expect(tonightStart(Date.UTC(2026, 11, 22, 1), 165)).toBe(Date.UTC(2026, 11, 22, 1));
  });

  it("covers a full observing night with the −6°, −12°, and −18° twilight transitions in order", () => {
    const start = tonightStart(DEC_SOLSTICE, GREENSBORO.longitude);
    const { bands, moon, moonrise, moonset } = modelTonight(GREENSBORO, start);
    expect(bands.map(({ band }) => band)).toEqual([
      "Daylight", "Civil twilight", "Nautical twilight", "Astronomical twilight", "Night",
      "Astronomical twilight", "Nautical twilight", "Civil twilight", "Daylight",
    ]);
    expect(bands[0].begin).toBe(start);
    expect(bands.at(-1)?.end).toBe(start + TONIGHT_DAY);
    expect(bands.map(({ end }) => end).slice(0, -1)).toEqual(bands.slice(1).map(({ begin }) => begin));
    expect(moon[0].time).toBe(start);
    expect(moon.at(-1)?.time).toBe(start + TONIGHT_DAY);
    expect(moon.every(({ altitude }) => Math.abs(altitude) <= 90)).toBe(true);
    expect(moonrise).toEqual(expect.any(Number));
    expect(moonset).toEqual(expect.any(Number));
    expect(moonrise).toBeGreaterThan(start);
    expect(moonset).toBeLessThan(start + TONIGHT_DAY);
    const moonAtTime = moonNow(GREENSBORO, DEC_SOLSTICE);
    expect(moonAtTime.illumination).toBeGreaterThan(0);
    expect(moonAtTime.illumination).toBeLessThan(1);
  });

  it.each([
    [JUN_SOLSTICE, "Daylight"],
    [DEC_SOLSTICE, "Night"],
  ])("represents the pole as a continuous %s band when the Sun stays on one side of all thresholds", (now, band) => {
    const start = tonightStart(now, 0);
    const ephemeris = modelTonight({ latitude: 90, longitude: 0, elevation: 0 }, start);
    expect(ephemeris.bands).toEqual([{ begin: start, end: start + TONIGHT_DAY, band }]);
    expect(ephemeris.moonrise).toBeNull();
    expect(ephemeris.moonset).toBeNull();
  });

  it("projects a fixed J2000 target from upper to lower transit across an equatorial site", () => {
    const start = tonightStart(DEC_SOLSTICE, 0);
    const samples = targetAltitudes({ latitude: 0, longitude: 0, elevation: 0 }, start, { ra: 0, dec: 0 });
    const altitudes = samples.map(({ altitude }) => altitude);
    expect(Math.max(...altitudes)).toBeGreaterThan(88);
    expect(Math.min(...altitudes)).toBeLessThan(-88);
  });
});

describe("Plan input validation", () => {
  it("accepts manual numeric coordinates including sea level, and rejects malformed site storage", () => {
    expect(parseObservingSite({ latitude: 0, longitude: 0, elevation: 0 })).toEqual({ latitude: 0, longitude: 0, elevation: 0 });
    expect(parseObservingSite({ ...GREENSBORO, elevation: "250" })).toBeNull();
    expect(parseObservingSite({ ...GREENSBORO, latitude: -91 })).toBeNull();
    expect(parseObservingSite({ ...GREENSBORO, longitude: Infinity })).toBeNull();
    expect(parseObservingSite(null)).toBeNull();
  });

  it("accepts decimal RA hours and signed Dec degrees, and rejects the exclusive 24-hour bound", () => {
    expect(parseSkyTarget("5.5881", "−5.3911")).toEqual({ ra: 5.5881, dec: -5.3911 });
    expect(parseSkyTarget("0", "0")).toEqual({ ra: 0, dec: 0 });
    expect(parseSkyTarget("", "0")).toBeNull();
    expect(parseSkyTarget("24", "0")).toBeNull();
    expect(parseSkyTarget("0", "91")).toBeNull();
  });
});
