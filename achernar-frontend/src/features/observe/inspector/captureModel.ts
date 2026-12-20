/*
 * Capture tab words (redesign plan 6.1.5, 4.8). Pure.
 *
 * Formatters the shared lib/format kit does not have yet (byte sizes, a
 * local wall-clock time, a short checksum) live here until it does.
 */

import type { CaptureResult } from "@/api/achernar";
import { formatExposure, formatNumber, formatTemperature, MIDDOT, NO_DATA, TIMES, withUnit } from "@/lib/format";

/** Kept verbatim from CameraControls (plan 4.4, 6.1.5). The first sentence is the policy's name. */
export const RETENTION_POLICY_NAME = "Keep camera originals";
export const RETENTION_NOTE =
  " Capture requests retain camera originals; automatic deletion is unavailable. A persistent camera copy must be verified separately.";
export const DEDICATED_STILL_SECONDARY = "RAW + JPEG + FITS bundle";
/**
 * A dedicated still sets the body's shutter to the step nearest the requested
 * exposure (daemon api/camera.rs apply_exposure, nearest_shutter), and the
 * body keeps it. Shown when the camera has a shutter control.
 */
export const SHUTTER_FOLLOWS_EXPOSURE = "Capture sets the camera's shutter to the step nearest this exposure, and it stays set afterwards.";

export function shutterNote(choices: readonly string[], seconds: number, bulb: boolean): string {
  const steps = choices.map((label) => {
    const [n, d = "1"] = label.trim().replace(/["'s]$/i, "").split("/");
    return Number(n) / Number(d);
  });
  const longest = Math.max(0, ...steps.filter(Number.isFinite));
  if (longest <= 0 || seconds <= longest) return SHUTTER_FOLLOWS_EXPOSURE;
  return bulb
    ? "Capture uses bulb above " + formatExposure(longest) + ". Abort exposure saves the shorter frame."
    : "This camera will shorten the exposure to " + formatExposure(longest) + ".";
}
export const SESSION_FOOTNOTE = "The rig's archive is not browsable from here yet (planned).";
export const NO_SESSION_CAPTURES = "No captures from this browser session yet.";
export const TEMPERATURE_MISSING = "missing: no sensor thermometer";

const pad2 = (n: number) => String(n).padStart(2, "0");

/** "23:44:10", this device's local time. */
export function clockTime(epochMs: number): string {
  const d = new Date(epochMs);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}

/**
 * "Exposing · est. 42 of 120 s · ends ≈ 23:44:10 (estimate)" from the
 * progress label (`captureProgress`) and the remaining estimate.
 */
export function exposingLine(progressLabel: string, endsAt: number | null): string {
  return endsAt === null ? progressLabel : `${progressLabel} ${MIDDOT} ends ≈ ${clockTime(endsAt)} (estimate)`;
}

/** SI byte sizes: "812 B", "24.1 MB". */
export function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return NO_DATA;
  const units = ["B", "kB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return withUnit(formatNumber(value, { decimals: unit === 0 ? 0 : 1 }), units[unit]);
}

/** The first 12 hex digits of a checksum, enough to tell bundles apart at a glance. */
export function shortSha(sha256: string): string {
  return sha256.length > 12 ? `${sha256.slice(0, 12)}…` : sha256;
}

export function frameSize(result: Pick<CaptureResult, "width" | "height">): string {
  return `${result.width}${TIMES}${result.height}`;
}

/** The delivered exposure as the camera named it ("1/30 s"), else in seconds. */
export function appliedExposure(meta: CaptureResult["metadata"]): string {
  return meta.shutter && meta.shutter.toLowerCase() !== "bulb" ? formatExposure(meta.shutter) : formatExposure(meta.exposure);
}

/** "−0.58 stop": the daemon's signed error between delivered and requested. */
export function stopsError(stops: number | null | undefined): string {
  if (typeof stops !== "number" || !Number.isFinite(stops)) return NO_DATA;
  return withUnit(formatNumber(stops, { decimals: 2, signed: true }), "stop");
}

/** Applied vs requested (plan 6.1.5): "Applied 1/30 s · asked 0.05 s · −0.58 stop". */
export function exposureComparison(meta: CaptureResult["metadata"]): string {
  return [
    `${meta.aborted ? "Ended early by Abort · " : ""}Applied ${appliedExposure(meta)}`,
    `asked ${formatExposure(meta.requested_exposure)}`,
    stopsError(meta.exposure_error_stops),
  ].join(` ${MIDDOT} `);
}

/** A DSLR has no sensor thermometer and says so; a measured or estimated value is shown with its kind. */
export function temperatureText(meta: CaptureResult["metadata"]): string {
  switch (meta.temperature_state) {
    case "measured":
      return formatTemperature(meta.temperature);
    case "estimated":
      return `${formatTemperature(meta.temperature)} (estimated)`;
    default:
      return TEMPERATURE_MISSING;
  }
}

/** The asset roles in operator words. */
export const ASSET_ROLE: Readonly<Record<string, string>> = {
  native_raw: "Camera raw",
  camera_jpeg: "Camera JPEG",
  sensor_fits: "Sensor FITS",
  analysis_luma: "Analysis luma",
  thumbnail: "Thumbnail",
  calibrated_fits: "Calibrated FITS",
};

export function assetRole(role: string): string {
  return ASSET_ROLE[role] ?? role;
}
