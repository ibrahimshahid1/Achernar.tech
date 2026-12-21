import { useId, useState, type KeyboardEvent } from "react";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { StatusChip } from "@/components/instrument/StatusChip";
import { useCommandStore, levelOf, type LifecycleState } from "@/lib/commands/lifecycle";
import { useNow } from "@/lib/telemetry/statusStore";
import { useActivityRows, type ActivityRow } from "./activityModel";
import { sessionStartedAt } from "./sessionHistory";
import { timelineSegments, timelineWindow, type Range } from "./timelineModel";

type Lane = "Camera" | "Commands" | "Link" | "Alerts";
const LANES: readonly Lane[] = ["Camera", "Commands", "Link", "Alerts"];
const LANE_HEIGHT = 22;
const CHART_WIDTH = 800;
const CHART_HEIGHT = LANE_HEIGHT * LANES.length;

const LIFECYCLE_LABEL: Record<LifecycleState, string> = {
  idle: "Idle",
  requested: "Requested",
  accepted: "Accepted",
  "in-progress": "In progress",
  verified: "Verified",
  "verified-late": "Verified · late",
  "applied-differently": "Applied differently",
  "not-verifiable": "Not verifiable",
  "verify-timeout": "Verification timed out",
  rejected: "Rejected",
  "not-sent": "Not sent",
  indeterminate: "Indeterminate",
  aborted: "Aborted",
};

function laneOf(row: ActivityRow): Lane {
  if (row.source === "Capture" || row.source === "Camera") return "Camera";
  if (row.source === "Command") return "Commands";
  if (row.source === "Link") return "Link";
  return "Alerts";
}

function timeLabel(at: number, utc = false) {
  return new Date(at).toLocaleTimeString([], { hour12: false, ...(utc ? { timeZone: "UTC" } : {}) });
}

function keySelect(event: KeyboardEvent<SVGGElement>, onSelect: () => void) {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    onSelect();
  }
}

function segmentColor(row: ActivityRow) {
  if (row.action === "error" || row.action === "Lost") return "fill-status-critical";
  if (row.action === "Stale" || row.action === "processing") return "fill-status-caution";
  if (row.action === "streaming" || row.action === "Live") return "fill-chart-1";
  return "fill-surface-3";
}

export default function Timeline() {
  const now = useNow();
  const id = useId();
  const rows = useActivityRows();
  const records = useCommandStore((state) => state.records);
  const [range, setRange] = useState<Range>("15m");
  const [frozenAt, setFrozenAt] = useState<number | null>(null);
  const [selection, select] = useState<readonly ActivityRow[]>([]);
  const { from, to } = timelineWindow(frozenAt ?? now, sessionStartedAt, range);
  const x = (at: number) => ((at - from) * CHART_WIDTH) / (to - from);
  const y = (lane: Lane) => LANES.indexOf(lane) * LANE_HEIGHT + LANE_HEIGHT / 2;
  const segments = [...timelineSegments(rows, "Camera", from, to), ...timelineSegments(rows, "Link", from, to)];
  const visibleCamera = segments.filter(({ row }) => row.source === "Camera").at(-1)?.row;
  const visibleLink = segments.filter(({ row }) => row.source === "Link").at(-1)?.row;
  // Keep request, acceptance and terminal marks. Bins combine events close
  // together so overlapping markers are each readable in the details pane.
  const lifecycle = Object.values(records).flatMap((record) =>
    record.history
      .filter((state) => state.state !== "idle")
      .map(({ at, state }): ActivityRow => ({
        at,
        id: `${record.id}:${state}:${at}`,
        source: "Command",
        device: record.target,
        action: record.action,
        label: LIFECYCLE_LABEL[state],
        level: levelOf({ state, notSent: record.notSent }),
        detail: state === record.state ? (record.error?.message ?? record.verdict?.label ?? null) : null,
      })),
  );
  const existing = new Set(lifecycle.map((entry) => entry.id));
  const events = [
    ...lifecycle,
    ...rows.filter(
      (row) =>
        row.source !== "Link" &&
        (row.source !== "Camera" || row.action === "error") &&
        (row.source !== "Command" || (!records[row.id] && !existing.has(row.id))),
    ),
  ];
  const bins = new Map<string, ActivityRow[]>();
  for (const row of events) {
    if (row.at < from || row.at > to) continue;
    const key = `${laneOf(row)}:${Math.floor(x(row.at) / 26)}`;
    const bin = bins.get(key);
    if (bin) bin.push(row);
    else bins.set(key, [row]);
  }

  return (
    <div className="grid min-w-0 gap-2 p-2 text-sm" data-slot="observe-timeline">
      <div className="flex flex-wrap gap-2">
        <Select value={range} onValueChange={(value) => setRange(value as Range)}>
          <SelectTrigger aria-label="Timeline range">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="15m">15 min</SelectItem>
            <SelectItem value="1h">1 h</SelectItem>
            <SelectItem value="session">Since load</SelectItem>
          </SelectContent>
        </Select>
        <Button
          variant="outline"
          size="sm"
          aria-pressed={frozenAt === null}
          onClick={() => setFrozenAt(frozenAt === null ? now : null)}
        >
          Follow
        </Button>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-fg-secondary">
        {visibleCamera && <span>Camera · {visibleCamera.label}</span>}
        {visibleLink && <span>Link · {visibleLink.label}</span>}
      </div>
      <div className="grid grid-cols-[auto_minmax(0,1fr)] items-start gap-x-2">
        <div className="grid h-[88px] grid-rows-4 items-center text-xs text-fg-secondary">
          {LANES.map((lane) => (
            <span key={lane}>{lane}</span>
          ))}
        </div>
        <svg
          role="group"
          aria-label="Session timeline"
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          preserveAspectRatio="none"
          className="h-[88px] w-full bg-plot"
        >
          <defs>
            <pattern id={id} patternUnits="userSpaceOnUse" width="8" height="8">
              <path d="M -2 2 l 4 -4 M 0 8 l 8 -8 M 6 10 l 4 -4" className="stroke-viz-cursor" strokeWidth="1" />
            </pattern>
          </defs>
          {LANES.map((lane) => (
            <line key={lane} x1={0} y1={y(lane)} x2={CHART_WIDTH} y2={y(lane)} className="stroke-viz-grid" />
          ))}
          {segments.map(({ row, start, end }) => {
            const hatched = row.action === "exposing";
            return (
              <g
                key={row.id}
                role="button"
                tabIndex={0}
                className="cursor-pointer"
                aria-label={`${row.label} · ${timeLabel(start)} to ${timeLabel(end)} local`}
                onClick={() => select([row])}
                onKeyDown={(event) => keySelect(event, () => select([row]))}
              >
                <rect
                  x={x(start)}
                  y={y(laneOf(row)) - 7}
                  width={Math.max(2, x(end) - x(start))}
                  height={14}
                  data-estimated={hatched || undefined}
                  className={hatched ? "stroke-viz-cursor" : segmentColor(row)}
                  fill={hatched ? `url(#${id})` : undefined}
                />
              </g>
            );
          })}
          {[...bins.entries()].map(([key, bin]) => {
            const first = bin[0];
            const xx = Math.max(7, Math.min(CHART_WIDTH - 7, x(first.at)));
            const yy = y(laneOf(first));
            const name = bin.length > 1 ? `${bin.length} ${laneOf(first).toLowerCase()} events` : first.label;
            return (
              <g
                key={key}
                role="button"
                tabIndex={0}
                className="cursor-pointer"
                aria-label={`${name} · ${timeLabel(first.at)} local`}
                onClick={() => select(bin)}
                onKeyDown={(event) => keySelect(event, () => select(bin))}
              >
                <path d={`M ${xx} ${yy - 9} l 9 9 -9 9 -9 -9 Z`} className="fill-viz-cursor stroke-viz-grid" />
              </g>
            );
          })}
        </svg>
        <span className="text-xs text-fg-secondary">UTC</span>
        <div className="flex justify-between font-mono text-xs">
          <span>{timeLabel(from, true)}</span>
          <span>{timeLabel(to, true)}</span>
        </div>
        <span className="text-xs text-fg-secondary">Local</span>
        <div className="flex justify-between font-mono text-xs">
          <span>{timeLabel(from)}</span>
          <span>{timeLabel(to)}</span>
        </div>
      </div>
      {selection.length > 0 && (
        <section className="grid gap-1 border border-border p-2" aria-label="Timeline event details">
          <Button variant="ghost" size="sm" className="justify-self-end" onClick={() => select([])}>
            Close details
          </Button>
          {selection.map((row) => (
            <div key={row.id} className="border-b border-border-subtle py-1 break-words">
              <StatusChip label={row.label} level={row.level} />
              <p className="font-mono text-xs">
                {new Date(row.at).toISOString()} · {row.action}
              </p>
              {row.detail && <p className="text-fg-secondary">{row.detail}</p>}
            </div>
          ))}
        </section>
      )}
    </div>
  );
}
