import { useQuery, useQueryClient } from "@tanstack/react-query";
import { achernarApi, type DiscoverableEquipment } from "@/api/achernar";
import type { EquipmentEvent } from "@/types/achernar";
import { drainJournal, journalContinues, newestFirst } from "@/lib/equipmentJournal";
import { normaliseKind } from "@/lib/commands/daemonErrors";
import { Section } from "./Controls";

const page = (since_seq: number, limit: number) => achernarApi.getEquipmentEvents({ since_seq, limit });
export function RecentEvents({ kind, rig }: { kind: DiscoverableEquipment; rig: string }) {
  const client = useQueryClient();
  const queryKey = ["equipment", "journal", rig];
  const { data, isError } = useQuery({
    queryKey,
    refetchInterval: 4000,
    retry: false,
    queryFn: async () => {
      const previous = client.getQueryData<EquipmentEvent[]>(queryKey) ?? [];
      const anchor = previous[0];
      const reuse = !anchor || (await journalContinues(page, anchor));
      const { events } = await drainJournal(page, reuse ? (anchor?.seq ?? 0) : 0, 250, 4);
      return newestFirst(reuse ? previous : [], events, 500);
    },
  });
  const events = data?.filter((e) => e.device_kind && normaliseKind(e.device_kind) === kind).slice(0, 8);
  return (
    <Section title="Recent events">
      {isError ? (
        <p>Journal unavailable</p>
      ) : !events?.length ? (
        <p className="text-sm text-fg-secondary">{data ? "No recent device events" : "Reading journal…"}</p>
      ) : (
        events.map((e) => (
          <details key={e.event_id} className="text-sm">
            <summary className="cursor-pointer">
              <time dateTime={e.at_utc} className="font-mono text-fg-secondary">
                {new Date(e.at_utc).toLocaleTimeString()}
              </time>{" "}
              · {e.kind.replaceAll("_", " ")}
            </summary>
            <pre className="max-h-48 overflow-auto whitespace-pre-wrap text-xs wrap-anywhere">
              {JSON.stringify(e.payload, null, 2)}
            </pre>
          </details>
        ))
      )}
    </Section>
  );
}
