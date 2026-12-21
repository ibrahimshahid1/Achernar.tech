import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { HttpError, httpJson } from "@/api/http";
import { Pane } from "@/components/instrument/Pane";
import { TimeSeries } from "@/components/instrument/TimeSeries";
import { staticSource, type SeriesSpec } from "@/components/instrument/timeSeriesModel";
import { env } from "@/env";
import FocusDrift from "@/features/observe/focus/FocusDrift";
import { focusDaemonReachable, NO_FOCUS_HTTP } from "@/features/observe/focus/useFocusRunStatus";
import { useStatusStore } from "@/lib/telemetry/statusStore";

interface DriftEvent {
  id: string;
  predicted_drift: number;
  created_at: string;
}

const SERIES: SeriesSpec[] = [{ id: "drift", slot: 1, label: "Predicted drift", unit: "steps" }];

function unixSeconds(timestamp: string) {
  const sqliteUtc = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?$/;
  const value = sqliteUtc.test(timestamp) ? timestamp.replace(" ", "T") + "Z" : timestamp;
  return Date.parse(value) / 1000;
}

function useDriftHistory(enabled: boolean) {
  const rig = useStatusStore((s) => s.data?.daemon_id ?? s.data?.hardware_id);
  return useQuery({
    queryKey: ["focus-drift-history", env.daemonApiBase, rig],
    queryFn: ({ signal }) => httpJson<{ events: DriftEvent[] }>(`${env.daemonApiBase}/focus/drift/history`, { signal }),
    enabled,
    staleTime: 60_000,
    refetchInterval: 60_000,
    retry: false,
  });
}

export default function DriftHistory() {
  const direct = focusDaemonReachable();
  const status = useStatusStore((s) => s.data);
  const history = useDriftHistory(direct && !!status);
  const source = useMemo(() => {
    const values = new Map<number, number>();
    // The daemon returns newest first. Keep the most recent row per timestamp.
    for (const event of history.data?.events ?? []) {
      const time = unixSeconds(event.created_at);
      if (Number.isFinite(time) && Number.isFinite(event.predicted_drift) && !values.has(time))
        values.set(time, event.predicted_drift);
    }
    const times = [...values.keys()].sort((a, b) => a - b);
    return staticSource([times, times.map((time) => values.get(time) ?? null)]);
  }, [history.data]);
  const notice = !direct
    ? NO_FOCUS_HTTP
    : !status
      ? "Hardware status unavailable"
      : history.error instanceof HttpError && [404, 501].includes(history.error.status)
        ? "Drift history is unavailable in this daemon build"
        : history.isError
          ? "Could not read drift evaluations"
          : history.isPending
            ? "Checking drift history…"
            : source.read()[0].length === 0
              ? "No recorded drift evaluations"
              : null;
  return (
    <section id="drift" aria-label="Focus drift advisory" className="min-w-0 bg-surface-1">
      <FocusDrift />
      <Pane title="Drift history" headingLevel={3} bodyClassName="grid gap-2 p-2">
        {notice ? (
          <p className="text-sm text-fg-secondary">{notice}</p>
        ) : (
          <>
            <TimeSeries source={source} series={SERIES} height={160} label="Recorded focus drift predictions" />
            <p className="text-xs text-fg-secondary">
              Recorded predictions in focuser steps. The daemon history does not include prediction intervals.
            </p>
          </>
        )}
      </Pane>
    </section>
  );
}
