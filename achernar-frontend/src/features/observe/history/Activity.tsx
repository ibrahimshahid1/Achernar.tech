import { useMemo, useRef, useState } from "react";
import { StatusChip } from "@/components/instrument/StatusChip";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { LEVEL_LABEL, isElevated } from "@/lib/status/vocabulary";
import { useActivityRows, type ActivityRow } from "./activityModel";

const ROW_HEIGHT = 44;
const VISIBLE_ROWS = 8;
const OVERSCAN = 4;

function exportActivity(rows: readonly unknown[]) {
  const file = new Blob([JSON.stringify(rows, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(file);
  const a = document.createElement("a");
  a.href = url;
  a.download = `achernar-activity-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Filter({
  label,
  value,
  choices,
  set,
}: {
  label: string;
  value: string;
  choices: Readonly<Record<string, string>>;
  set: (value: string) => void;
}) {
  return (
    <Select value={value} onValueChange={set}>
      <SelectTrigger aria-label={label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {Object.entries(choices).map(([id, name]) => (
          <SelectItem key={id} value={id}>
            {name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export default function Activity({ exportRows }: {
  exportRows?: (rows: readonly ActivityRow[]) => readonly unknown[];
}) {
  const rows = useActivityRows();
  const viewport = useRef<HTMLDivElement>(null);
  const [severity, setSeverity] = useState("all");
  const [device, setDevice] = useState("all");
  const [scrollTop, setScrollTop] = useState(0);
  const [selected, select] = useState<ActivityRow | null>(null);
  const devices = useMemo(() => {
    const choices: Record<string, string> = { all: "All devices" };
    for (const row of rows) {
      if (row.device) choices[row.device] = row.device.replaceAll("_", " ");
    }
    return choices;
  }, [rows]);
  const filtered = rows.filter((row) => {
    const levelMatch = severity === "all" || (severity === "elevated" ? isElevated(row.level) : severity === row.level);
    return levelMatch && (device === "all" || device === row.device);
  });
  const first = Math.min(Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN), Math.max(0, filtered.length - 1));
  const visible = filtered.slice(first, first + VISIBLE_ROWS + 2 * OVERSCAN);

  const reset = () => {
    if (viewport.current) viewport.current.scrollTop = 0;
    setScrollTop(0);
    select(null);
  };

  return (
    <div className="grid min-w-0 gap-2 p-2" data-slot="observe-activity">
      <div className="flex flex-wrap gap-2">
        <Filter
          label="Activity severity"
          value={severity}
          set={(value) => {
            reset();
            setSeverity(value);
          }}
          choices={{
            all: "All severities",
            elevated: "Caution and above",
            caution: "Caution",
            serious: "Serious",
            critical: "Critical",
          }}
        />
        <Filter
          label="Activity device"
          value={device}
          set={(value) => {
            reset();
            setDevice(value);
          }}
          choices={devices}
        />
        <Button variant="outline" size="sm" disabled={!filtered.length} onClick={() => exportActivity(exportRows?.(filtered) ?? filtered)}>
          Export JSON
        </Button>
      </div>
      {selected && (
        <section aria-label="Activity details" className="grid gap-1 border border-border p-2 break-words text-sm">
          <div className="flex flex-wrap items-start gap-2">
            <StatusChip level={selected.level} label={selected.label} />
            <Button variant="ghost" size="sm" className="ms-auto" onClick={() => select(null)}>
              Close details
            </Button>
          </div>
          <div>
            {new Date(selected.at).toISOString()} · {selected.source} · {LEVEL_LABEL[selected.level]}
          </div>
          <div>{selected.action}</div>
          {selected.detail && <div className="text-fg-secondary">{selected.detail}</div>}
        </section>
      )}
      {filtered.length === 0 ? (
        <p className="text-sm text-fg-secondary">No activity matches these filters.</p>
      ) : (
        <div
          ref={viewport}
          className="max-h-80 overflow-auto"
          role="region"
          aria-label="Activity table"
          tabIndex={0}
          onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
        >
          <table
            aria-label="Activity since page load"
            aria-rowcount={filtered.length + 1}
            className="w-full min-w-[36rem] table-fixed text-left text-sm"
          >
            <thead className="sticky top-0 bg-surface-1 text-fg">
              <tr>
                <th scope="col" className="w-20 px-1 py-1">
                  Local time
                </th>
                <th scope="col" className="w-20 px-1 py-1">
                  Source
                </th>
                <th scope="col" className="px-1 py-1">
                  Action
                </th>
                <th scope="col" className="w-36 px-1 py-1">
                  State
                </th>
                <th scope="col" className="w-52 px-1 py-1">
                  Detail
                </th>
              </tr>
            </thead>
            <tbody>
              {first > 0 && (
                <tr aria-hidden="true">
                  <td colSpan={5} style={{ height: first * ROW_HEIGHT }} />
                </tr>
              )}
              {visible.map((row, index) => (
                <tr
                  key={row.id}
                  aria-rowindex={first + index + 2}
                  className="border-b border-border-subtle"
                  style={{ height: ROW_HEIGHT }}
                >
                  <td className="px-1 font-mono">{new Date(row.at).toLocaleTimeString([], { hour12: false })}</td>
                  <td className="px-1">{row.source}</td>
                  <td className="px-1">
                    <Button
                      variant="ghost"
                      size="sm"
                      className="max-w-full justify-start px-1"
                      onClick={() => select(row)}
                    >
                      <span className="truncate">{row.action}</span>
                    </Button>
                  </td>
                  <td className="px-1">
                    <StatusChip className="line-clamp-1 max-h-10 overflow-hidden" level={row.level} label={row.label} />
                  </td>
                  <td className="truncate px-1 text-fg-secondary">{row.detail ?? "—"}</td>
                </tr>
              ))}
              {first + visible.length < filtered.length && (
                <tr aria-hidden="true">
                  <td colSpan={5} style={{ height: (filtered.length - first - visible.length) * ROW_HEIGHT }} />
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
