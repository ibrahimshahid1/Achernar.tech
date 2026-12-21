import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { achernarApi, type FocusDriftResponse } from "@/api/achernar";
import { PanelHeader, StatusChip } from "@/components/instrument";
import { env } from "@/env";
import { formatAge, formatNumber } from "@/lib/format";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { focusDaemonReachable, NO_FOCUS_HTTP } from "./useFocusRunStatus";

const ONE_MINUTE_MS = 60_000;
const amount = (n: number | null | undefined, decimals = 1, signed = false) => formatNumber(n, { decimals, signed });

function DriftForecast({ reading }: { reading: FocusDriftResponse }) {
  if (reading.status === "disabled") return <StatusChip level="off" label="Drift disabled in configuration" />;
  if (reading.status === "unavailable")
    return <StatusChip level="unknown" label="Drift unavailable" detail={reading.detail} />;
  if (reading.status === "uninitialized") {
    return (
      <StatusChip
        level="off"
        label="Waiting for verified focus measurements"
        detail="Simulator autofocus does not update the estimator."
      />
    );
  }

  const horizon = reading.horizon_s == null ? "—" : amount(reading.horizon_s / 60, 0) + " min";
  const temp = reading.temperature_c == null ? "—" : amount(reading.temperature_c) + " °C";
  return (
    <>
      <StatusChip level="normal" label="Estimating" detail={amount(reading.update_count, 0) + " updates"} />
      <dl className="grid grid-cols-2 items-center gap-1 font-mono text-sm tabular-nums">
        <dt>Drift in {horizon}</dt>
        <dd>
          {amount(reading.predicted_drift_steps, 0, true)} ± {amount(reading.confidence_interval_steps, 0)} steps (95%)
        </dd>
        <dt>Coefficient</dt>
        <dd>
          {amount(reading.temperature_coefficient_steps_per_c)} ± {amount(reading.temperature_coefficient_sigma)}{" "}
          steps/°C
        </dd>
        <dt>Drift rate</dt>
        <dd>{amount(reading.drift_rate_steps_per_s, 3, true)} steps/s</dd>
        <dt>Temperature</dt>
        <dd>
          {temp} {reading.temperature_state}
        </dd>
        <dt>Source</dt>
        <dd>
          {reading.temperature_source ?? "—"}
          {reading.temperature_age_ms != null ? " · " + formatAge(reading.temperature_age_ms) : ""}
        </dd>
      </dl>
      {reading.camera_sensor_fallback && (
        <p className="text-sm text-fg-secondary">Temperature from camera sensor fallback.</p>
      )}
      {reading.advice_detail ? (
        <StatusChip level="unknown" label="Advice unavailable" detail={reading.advice_detail} />
      ) : reading.refocus_recommended == null ? (
        <StatusChip level="unknown" label="Refocus advice unavailable" />
      ) : (
        <StatusChip
          level={reading.refocus_recommended ? "caution" : "normal"}
          label={reading.refocus_recommended ? "Refocus advised" : "No refocus advised"}
          detail={[
            reading.time_to_refocus_s != null ? "≈ " + amount(reading.time_to_refocus_s / 60, 0) + " min" : null,
            reading.exceed_probability != null ? "P(exceed) " + amount(reading.exceed_probability, 2) : null,
            reading.refocus_threshold_steps != null
              ? "threshold " + amount(reading.refocus_threshold_steps) + " steps"
              : null,
            reading.threshold_source?.replaceAll("_", " "),
          ]
            .filter(Boolean)
            .join(" · ")}
        />
      )}
    </>
  );
}

export default function FocusDrift() {
  const status = useStatusStore((s) => s.data);
  const panel = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    if (!panel.current) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(panel.current);
    return () => observer.disconnect();
  }, []);
  const direct = focusDaemonReachable();
  const query = useQuery({
    queryKey: ["focus-drift", env.daemonApiBase, status?.daemon_id],
    enabled: direct && !!status && visible,
    queryFn: ({ signal }) => achernarApi.getFocusDrift(signal),
    refetchInterval: ONE_MINUTE_MS,
    staleTime: ONE_MINUTE_MS,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  });
  return (
    <>
      <PanelHeader title="Focus drift" headingLevel={3} />
      <div ref={panel} className="grid gap-2 p-2">
        <StatusChip variant="outline" level="standby" label="Advisory · displays drift and refocus advice" />
        {!direct ? (
          <StatusChip level="unsupported" label={NO_FOCUS_HTTP} />
        ) : !status ? (
          <StatusChip level="unknown" label="Hardware status unavailable" />
        ) : query.isError ? (
          <StatusChip level="unknown" label="Drift unavailable" />
        ) : query.data ? (
          <DriftForecast reading={query.data} />
        ) : (
          <StatusChip level="unknown" label="Checking drift…" />
        )}
      </div>
    </>
  );
}
