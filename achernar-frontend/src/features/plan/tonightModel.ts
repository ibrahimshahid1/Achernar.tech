import {
  Body, Equator, EquatorFromVector, Horizon, Illumination, Observer, RotateVector, Rotation_EQJ_EQD,
  SearchAltitude, SearchRiseSet, Spherical, VectorFromSphere,
} from "astronomy-engine";
import { parseNumberInput } from "@/lib/format";
import type { ObservingSite } from "./observingSite";

export const TONIGHT_HOUR = 3600_000;
export const TONIGHT_DAY = 24 * TONIGHT_HOUR;
const SAMPLE_INTERVAL = 10 * 60_000;

const SOLAR_BOUNDARIES = [-0.8333, -6, -12, -18] as const;
export const SKY_BANDS = ["Daylight", "Civil twilight", "Nautical twilight", "Astronomical twilight", "Night"] as const;
export type SkyBand = (typeof SKY_BANDS)[number];

export interface SkySegment {
  begin: number;
  end: number;
  band: SkyBand;
}

export interface AltitudeSample {
  time: number;
  altitude: number;
}

export interface SkyTarget {
  /** J2000 right ascension in decimal hours. */
  ra: number;
  /** J2000 declination in decimal degrees. */
  dec: number;
}

/** Central J2000 coordinates from VizieR (M31), and SIMBAD (M42 and M13). */
export const TARGETS = [
  { name: "M31 · Andromeda Galaxy", ra: 42 / 60 + 44.3 / 3600, dec: 41 + 16 / 60 + 8.5 / 3600 },
  { name: "M42 · Orion Nebula", ra: 5 + 35 / 60 + 17.3 / 3600, dec: -(5 + 23 / 60 + 28 / 3600) },
  { name: "M13 · Hercules Globular Cluster", ra: 16 + 41 / 60 + 41.634 / 3600, dec: 36 + 27 / 60 + 40.75 / 3600 },
] as const;

export function parseSkyTarget(raText: string, decText: string): SkyTarget | null {
  const ra = parseNumberInput(raText);
  const dec = parseNumberInput(decText);
  return ra !== null && ra >= 0 && ra < 24 && dec !== null && dec >= -90 && dec <= 90 ? { ra, dec } : null;
}

/** A 24-hour window starting at the most recent mean solar noon at this longitude.
 * The top-axis time zone is separate because a remote site may be in a different zone.
 */
export function tonightStart(now: number, longitude: number): number {
  const solarNoon = 12 * TONIGHT_HOUR - Math.round(longitude / 15 * TONIGHT_HOUR);
  return Math.floor((now - solarNoon) / TONIGHT_DAY) * TONIGHT_DAY + solarNoon;
}

function atSite(site: ObservingSite): Observer {
  return new Observer(site.latitude, site.longitude, site.elevation);
}

function altitude(body: Body.Sun | Body.Moon, observer: Observer, time: number, refraction?: "normal") {
  const date = new Date(time);
  const { ra, dec } = Equator(body, date, observer, true, true);
  return Horizon(date, observer, ra, dec, refraction).altitude;
}

function bandForAltitude(altitudeDegrees: number): SkyBand {
  const index = SOLAR_BOUNDARIES.findIndex((boundary) => altitudeDegrees >= boundary);
  return index === -1 ? "Night" : SKY_BANDS[index];
}

function solarBands(observer: Observer, start: number): SkySegment[] {
  const end = start + TONIGHT_DAY;
  const boundaries = new Set([start, end]);
  for (const solarAltitude of SOLAR_BOUNDARIES) {
    for (const direction of [-1, 1]) {
      const crossing = SearchAltitude(Body.Sun, observer, direction, new Date(start), 1, solarAltitude);
      const time = crossing?.date.getTime();
      if (time !== undefined && time > start && time < end) boundaries.add(time);
    }
  }
  const points = [...boundaries].sort((a, b) => a - b);
  return points.slice(1).map((end, index) => {
    const begin = points[index];
    return { begin, end, band: bandForAltitude(altitude(Body.Sun, observer, (begin + end) / 2)) };
  });
}

function sampleAltitude(start: number, sample: (time: number) => number): AltitudeSample[] {
  return Array.from({ length: TONIGHT_DAY / SAMPLE_INTERVAL + 1 }, (_, i) => {
    const time = start + i * SAMPLE_INTERVAL;
    return { time, altitude: sample(time) };
  });
}

function moonEvent(observer: Observer, start: number, direction: -1 | 1): number | null {
  const event = SearchRiseSet(Body.Moon, observer, direction, new Date(start), 1)?.date.getTime();
  return event !== undefined && event >= start && event < start + TONIGHT_DAY ? event : null;
}

export function modelTonight(site: ObservingSite, start: number) {
  const observer = atSite(site);
  return {
    bands: solarBands(observer, start),
    moon: sampleAltitude(start, (time) => altitude(Body.Moon, observer, time, "normal")),
    moonrise: moonEvent(observer, start, 1),
    moonset: moonEvent(observer, start, -1),
  };
}

export function moonNow(site: ObservingSite, now: number) {
  return {
    altitude: altitude(Body.Moon, atSite(site), now, "normal"),
    illumination: Illumination(Body.Moon, new Date(now)).phase_fraction,
  };
}

export function targetAltitudes(site: ObservingSite, start: number, target: SkyTarget): AltitudeSample[] {
  const observer = atSite(site);
  const j2000 = new Spherical(target.dec, target.ra * 15, 1);
  return sampleAltitude(start, (time) => {
    const date = new Date(time);
    const rotated = RotateVector(Rotation_EQJ_EQD(date), VectorFromSphere(j2000, date));
    const { ra, dec } = EquatorFromVector(rotated);
    return Horizon(date, observer, ra, dec, "normal").altitude;
  });
}
