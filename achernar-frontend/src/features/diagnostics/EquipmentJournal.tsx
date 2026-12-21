import { useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useShallow } from "zustand/react/shallow";
import { achernarApi } from "@/api/achernar";
import { Pane } from "@/components/instrument/Pane";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { normaliseKind } from "@/lib/commands/daemonErrors";
import { drainJournal, journalContinues, newestFirst } from "@/lib/equipmentJournal";
import { formatTimestamp, NO_DATA } from "@/lib/format";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { EquipmentEvent } from "@/types/achernar";

const JOURNAL_LIMIT = 200;
const PAGE_SIZE = 500;
const PAGE_BUDGET = 40;
const POLL_INTERVAL_MS = 2000;
const ALL = "all";
const RIG = "rig";

const words = (value: string) => value.replaceAll("_", " ");
const eventKind = (value: unknown) => (typeof value === "string" && value.trim() ? value.trim() : "");
function deviceKind(value: unknown) {
  const kind = eventKind(value);
  return kind ? (normaliseKind(kind) ?? kind.toLowerCase()) : RIG;
}

function deviceName(kind: string) {
  if (kind === RIG) return "Rig";
  if (kind === "filter_wheel") return "Filter wheel";
  if (kind === "safety_monitor") return "Safety monitor";
  return kind[0].toUpperCase() + words(kind.slice(1));
}

function EventTime({ timestamp }: { timestamp?: string | null }) {
  const parsed = typeof timestamp === "string" ? Date.parse(timestamp) : NaN;
  if (!Number.isFinite(parsed)) return NO_DATA;
  return <time dateTime={new Date(parsed).toISOString()}>{formatTimestamp(parsed, "utc")}</time>;
}

function EventPayload({ event }: { event: EquipmentEvent }) {
  const hasDetail = event.payload != null || !!event.connection_id || !!event.command_id || !!event.device_time;
  if (!hasDetail) return <span>{NO_DATA}</span>;
  const payload = event.payload == null ? "" : (JSON.stringify(event.payload, null, 2) ?? "");
  return (
    <details className="min-w-0">
      <summary className="w-fit cursor-pointer rounded-sm text-link">Details</summary>
      {(event.connection_id || event.command_id || event.device_time) && (
        <dl className="mt-1 space-y-1 text-xs">
          {event.connection_id && (
            <div>
              <dt className="text-fg-secondary">Connection</dt>
              <dd className="break-all font-mono">{event.connection_id}</dd>
            </div>
          )}
          {event.command_id && (
            <div>
              <dt className="text-fg-secondary">Command</dt>
              <dd className="break-all font-mono">{event.command_id}</dd>
            </div>
          )}
          {event.device_time && (
            <div>
              <dt className="text-fg-secondary">Device time</dt>
              <dd className="break-all font-mono">{event.device_time}</dd>
            </div>
          )}
        </dl>
      )}
      {payload && (
        <pre className="mt-1 max-h-36 overflow-y-auto whitespace-pre-wrap text-xs wrap-anywhere">
          {payload.length > 4096 ? payload.slice(0, 4096) + "…" : payload}
        </pre>
      )}
    </details>
  );
}

function JournalRows({ rows }: { rows: readonly EquipmentEvent[] }) {
  return (
    <ol aria-label="Journal events, newest first" className="max-h-120 divide-y divide-border-subtle overflow-auto">
      {rows.map((event) => (
        <li key={`${event.seq}-${event.event_id ?? ""}`} className="min-w-0 space-y-1 px-1 py-2 text-sm">
          <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-1">
            <span className="font-mono text-xs text-fg-secondary">#{event.seq}</span>
            <span className="font-mono text-xs text-fg-secondary">
              <EventTime timestamp={event.at_utc} />
            </span>
            <span className="text-fg-secondary">{deviceName(deviceKind(event.device_kind))}</span>
            <strong className="min-w-0 wrap-anywhere">{words(eventKind(event.kind)) || "Unknown event"}</strong>
          </div>
          <EventPayload event={event} />
        </li>
      ))}
    </ol>
  );
}

/** The rig-wide daemon journal is separate from commands seen by this browser. */
export function EquipmentJournal() {
  const client = useQueryClient();
  const { live, transport, daemonId, hardwareId } = useStatusStore(
    useShallow((s) => ({
      live: s.data !== undefined,
      transport: s.transport,
      daemonId: s.lastGood?.daemon_id ?? null,
      hardwareId: s.lastGood?.hardware_id ?? null,
    })),
  );
  const [device, setDevice] = useState(ALL);
  const [kind, setKind] = useState(ALL);
  const queryKey = ["diagnostics", "equipment-events", transport, daemonId, hardwareId];
  const journal = useQuery({
    queryKey,
    enabled: live,
    refetchInterval: POLL_INTERVAL_MS,
    retry: false,
    queryFn: async ({ signal }) => {
      const fetchPage = async (since_seq: number, limit: number) => {
        signal.throwIfAborted();
        const page = await achernarApi.getEquipmentEvents({ since_seq, limit });
        signal.throwIfAborted();
        return {
          ...page,
          events: page.events.filter((event) => event && Number.isSafeInteger(event.seq) && event.seq > 0),
        };
      };
      const previous = client.getQueryData<EquipmentEvent[]>(queryKey) ?? [];
      const anchor = previous[0];
      const continues = !anchor || (await journalContinues(fetchPage, anchor));
      const { events } = await drainJournal(fetchPage, continues ? (anchor?.seq ?? 0) : 0, PAGE_SIZE, PAGE_BUDGET);
      return newestFirst(continues ? previous : [], events, JOURNAL_LIMIT);
    },
  });
  const { devices, kinds, rows } = useMemo(() => {
    const events = journal.data ?? [];
    const devices = Array.from(new Set([RIG, ...events.map((event) => deviceKind(event.device_kind))])).sort();
    const kinds = Array.from(new Set(events.flatMap((event) => eventKind(event.kind) || []))).sort();
    const rows = events.filter(
      (event) =>
        (device === ALL || deviceKind(event.device_kind) === device) &&
        (kind === ALL || eventKind(event.kind) === kind),
    );
    return { devices, kinds, rows };
  }, [device, journal.data, kind]);
  const deviceOptions = devices.includes(device) || device === ALL ? devices : [...devices, device];
  const kindOptions = kinds.includes(kind) || kind === ALL ? kinds : [...kinds, kind];

  return (
    <Pane title="Equipment journal" data-slot="equipment-journal" bodyClassName="space-y-2 p-2">
      <p className="text-sm text-fg-secondary">
        Daemon events · latest {JOURNAL_LIMIT} · newest first. Guide steps use a separate stream.
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <Select value={device} onValueChange={setDevice}>
          <SelectTrigger aria-label="Journal device">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>All devices and rig</SelectItem>
            {deviceOptions.map((value) => (
              <SelectItem key={value} value={value}>
                {deviceName(value)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select value={kind} onValueChange={setKind}>
          <SelectTrigger aria-label="Journal event type">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>All event types</SelectItem>
            {kindOptions.map((value) => (
              <SelectItem key={value} value={value}>
                {words(value)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button
          variant="outline"
          size="sm"
          disabled={!live || journal.isFetching}
          onClick={() => void journal.refetch()}
        >
          {journal.isFetching ? "Reading journal…" : "Refresh journal"}
        </Button>
      </div>
      {!live && (
        <p role="status" className="text-sm text-fg-secondary">
          Journal refresh needs a live daemon link.
        </p>
      )}
      {journal.isError && (
        <p role="status" className="text-sm text-fg-secondary">
          {journal.error.message}
        </p>
      )}
      {!!rows.length && <JournalRows rows={rows} />}
      {live && journal.data && !rows.length && (
        <p className="text-sm text-fg-secondary">
          {device === ALL && kind === ALL ? "No equipment events yet." : "No events match these filters."}
        </p>
      )}
    </Pane>
  );
}
