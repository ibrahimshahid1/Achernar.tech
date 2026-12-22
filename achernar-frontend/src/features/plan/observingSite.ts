import { create } from "zustand";

export const OBSERVING_SITE_KEY = "achernar.observing-site.v1";

export interface ObservingSite {
  latitude: number;
  longitude: number;
  /** Elevation above sea level in metres. */
  elevation: number;
}

export const SITE_LIMITS = {
  latitude: { min: -90, max: 90 },
  longitude: { min: -180, max: 180 },
  elevation: { min: -1000, max: 10000 },
} as const;

export function parseObservingSite(value: unknown): ObservingSite | null {
  if (!value || typeof value !== "object") return null;
  const { latitude, longitude, elevation } = value as Partial<ObservingSite>;
  const within = (field: number | undefined, { min, max }: { min: number; max: number }): field is number =>
    typeof field === "number" && field >= min && field <= max;
  if (!within(latitude, SITE_LIMITS.latitude) || !within(longitude, SITE_LIMITS.longitude) ||
    !within(elevation, SITE_LIMITS.elevation)) return null;
  return { latitude, longitude, elevation };
}

function loadSite(): ObservingSite | null {
  try {
    return parseObservingSite(JSON.parse(localStorage.getItem(OBSERVING_SITE_KEY) ?? "null"));
  } catch {
    return null;
  }
}

export const useObservingSite = create<{
  site: ObservingSite | null;
  save: (site: ObservingSite | null) => boolean;
}>((set) => ({
  site: loadSite(),
  save: (site) => {
    set({ site });
    try {
      if (site) localStorage.setItem(OBSERVING_SITE_KEY, JSON.stringify(site));
      else localStorage.removeItem(OBSERVING_SITE_KEY);
      return true;
    } catch {
      return false;
    }
  },
}));
