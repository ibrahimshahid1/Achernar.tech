import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import { useActivityRows } from "@/features/observe/history/activityModel";
import { localClock } from "@/shell/stop";

export default function OverviewActivity() {
  const rows = useActivityRows().slice(0, 10);
  return (
    <Pane title="Recent activity" bodyClassName="p-3" data-region="activity">
      {rows.length === 0 ? (
        <p className="text-sm text-fg-secondary">No activity in this page session.</p>
      ) : (
        <ol className="divide-y divide-border-subtle" aria-label="Latest activity">
          {rows.map((row) => (
            <li
              key={row.id}
              className="grid min-w-0 grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-2 py-1 text-sm"
            >
              <time dateTime={new Date(row.at).toISOString()} className="font-mono text-fg-secondary">
                {localClock(row.at)}
              </time>
              <div className="min-w-0 wrap-anywhere">
                <div className="flex flex-wrap items-baseline gap-1">
                  <span className="font-mono">{row.action}</span>
                  <StatusChip level={row.level} label={row.label} />
                </div>
                {row.detail && <p className="text-fg-secondary">{row.detail}</p>}
              </div>
            </li>
          ))}
        </ol>
      )}
    </Pane>
  );
}
