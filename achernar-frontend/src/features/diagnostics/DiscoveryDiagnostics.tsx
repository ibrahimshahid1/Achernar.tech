import type { DiscoveryReport } from "@/api/achernar";
import { useCommandStore, type ActivityEntry } from "@/lib/commands/lifecycle";
import { formatTimestamp } from "@/lib/format";
import { StatusChip } from "@/components/instrument/StatusChip";
import { Facts } from "./Facts";

function scans(activity: readonly ActivityEntry[]) {
  const reports = new Map<string, ActivityEntry>();
  for (const entry of activity) {
    if (entry.action !== "equipment.discover") continue;
    const kind = typeof entry.payload.equipment_type === "string" ? entry.payload.equipment_type : "all";
    const key = `${kind}:${String(entry.payload.driver ?? "")}`;
    reports.set(key, entry);
  }
  return [...reports.values()].sort((a, b) => b.at - a.at);
}

function discoveryReport(result: ActivityEntry["result"]): DiscoveryReport | null {
  if (!result || !Array.isArray(result.probes) || !Array.isArray(result.cameras)) return null;
  return result as unknown as DiscoveryReport;
}

export function DiscoveryDiagnostics() {
  const activity = useCommandStore((state) => state.activity);
  const reports = scans(activity);
  if (reports.length === 0)
    return (
      <p className="text-fg-secondary">
        No discovery reports in this browser session. Use Equipment › Add device to run a probe.
      </p>
    );
  return (
    <div className="grid gap-2">
      {reports.map((entry) => {
        const report = discoveryReport(entry.result);
        const kind = String(entry.payload.equipment_type ?? "All devices").replaceAll("_", " ");
        const probes = [...(report?.probes ?? []), ...(report?.device_probes ?? [])];
        return (
          <details key={entry.recordId} className="border-b border-border-subtle pb-2">
            <summary className="cursor-pointer py-1">
              {kind} · {formatTimestamp(entry.at)}
            </summary>
            <StatusChip label={entry.label} level={entry.level} />
            {entry.error?.message && <p className="wrap-anywhere">{entry.error.message}</p>}
            {!report ? (
              <p className="text-fg-secondary">The command returned no discovery report.</p>
            ) : (
              <>
                <Facts items={{ "Scan reported at": report.scanned_at, "Probe rows": probes.length }} />
                <ul className="grid gap-1 py-1">
                  {probes.map((probe, index) => (
                    <li key={index} className="border-b border-border-subtle py-1 wrap-anywhere">
                      {probe.driver_label ?? probe.driver_id ?? "Driver"} · <code>{probe.status}</code>
                      {probe.device_count !== undefined && ` · ${probe.device_count} reported`}
                      {probe.detail && <p className="text-fg-secondary">{probe.detail}</p>}
                    </li>
                  ))}
                </ul>
                {report.notes?.map((note) => (
                  <p key={note} className="text-fg-secondary wrap-anywhere">
                    {note}
                  </p>
                ))}
              </>
            )}
          </details>
        );
      })}
    </div>
  );
}
