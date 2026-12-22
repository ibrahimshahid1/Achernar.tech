import { NO_DATA } from "@/lib/format";

const utc = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "medium", timeZone: "UTC" });

export function archiveTime(timestamp: string | null) {
  return timestamp === null ? NO_DATA : utc.format(new Date(timestamp));
}

export function archiveNumber(value: number | null, unit = "", decimals = 2) {
  if (value === null) return NO_DATA;
  return value.toLocaleString(undefined, { maximumFractionDigits: decimals }) + unit;
}

export function archiveSize(width: number | null, height: number | null) {
  return width !== null && height !== null ? `${width} × ${height}` : NO_DATA;
}
