import type { ActivityRow } from "./activityModel";

const RANGES = { "15m": 15 * 60_000, "1h": 3600_000, session: Infinity };
export type Range = keyof typeof RANGES;

export function timelineWindow(end: number, start: number, range: Range) {
  return { from: Math.min(end - 1000, Math.max(start, end - RANGES[range])), to: end };
}

export function timelineSegments(rows: readonly ActivityRow[], source: "Camera" | "Link", from: number, to: number) {
  const relevant = rows.filter((row) => row.source === source && row.at <= to).reverse();
  const spans = relevant.map((row, index) => ({
    row,
    start: Math.max(row.at, from),
    end: relevant[index + 1]?.at ?? to,
  }));
  return spans.filter(({ start, end }) => end >= start);
}
