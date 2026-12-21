import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { PanelHeader, StatusChip } from "@/components/instrument";
import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { displayBackgroundLevel, displayBackgroundNoise, useVisionFeed } from "@/lib/telemetry/visionObservation";
import { usePrefs } from "@/lib/theme/prefs";
import { useObserveCamera } from "../useObserveCamera";
import { PlateSolve } from "./PlateSolve";
import { qualityState, spread } from "./qualityModel";

function number(value: number | null | undefined, unit = "", digits = 2) {
  return value == null ? "—" : value.toFixed(digits) + unit;
}
function percent(value: number | null | undefined) {
  return value == null ? "—" : number(value * 100, "%");
}
function Readings({ rows }: { rows: Record<string, ReactNode> }) {
  return (
    <dl className="divide-y divide-border-subtle">
      {Object.entries(rows).map(([name, value]) => (
        <div key={name} className="flex flex-wrap justify-between gap-x-2 py-1">
          <dt className="text-fg-secondary">{name}</dt>
          <dd className="ms-auto text-end font-mono tabular-nums">{value ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}

export default function QualityTab() {
  const { session, ctx } = useObserveCamera();
  const descriptor = session.descriptor;
  const format =
    ctx.status?.camera?.latest_frame?.format ??
    descriptor?.formats.find((f) => f.index === descriptor.active_format_index)?.format;
  const feed = useVisionFeed();
  const raw = usePrefs((s) => s.rawInspectors);
  const { chip, obs: o } = qualityState(feed, !!defaultTelemetrySocketUrl(), !!ctx.status?.camera?.streaming, format);
  const bg = o && displayBackgroundLevel(o);
  const noise = o && displayBackgroundNoise(o);
  const gate = o?.saturationGate;
  const r = o?.starRejections;
  return (
    <div data-slot="quality-tab" className="grid min-w-0 gap-2 text-sm wrap-anywhere">
      <PanelHeader headingLevel={3} title="Live measurements" />
      <div className="grid min-w-0 gap-2 px-2">
        <StatusChip {...chip} variant="banner" />
        {o?.status === "AnalysisUnavailable" && (
          <p className="text-fg-secondary">
            {/m?jpe?g/i.test(format ?? "")
              ? "This 8-bit JPEG preview cannot be measured."
              : "This stream has no analysis data."}{" "}
            <Link className="text-link underline" to="/observe/focus">
              Focus by eye with the loupe
            </Link>
          </p>
        )}
        <div className="grid grid-cols-2 items-stretch gap-2">
          <section className="min-w-0 rounded-sm bg-surface-2 p-2">
            <h4 className="font-semibold">Classical HFR</h4>
            <p className="my-1 font-mono text-lg tabular-nums">{number(o?.hfrPx, " px")}</p>
            <p className="text-xs text-fg-secondary">Median · n {o?.starCountUsed ?? "—"}</p>
            <p className="mt-2 text-xs text-fg-secondary">Star spread, 1σ</p>
            <p className="font-mono text-xs">{spread(o?.hfrPx, o?.hfrLogSigma)}</p>
          </section>
          <section className="min-w-0 rounded-sm border border-border-strong p-2">
            <h4 className="flex flex-wrap items-center gap-1 font-semibold">
              FQE <StatusChip level="standby" variant="outline" label="SHADOW" />
            </h4>
            <p className="my-1 font-mono text-lg tabular-nums">{number(o?.fqeHfrPx, " px")}</p>
            <p className="text-xs text-fg-secondary">
              {o?.fqeModelVersion ?? "—"} · n {o?.fqeStarCount ?? "—"}
            </p>
            <p className="mt-2 text-xs text-fg-secondary">Model spread, 1σ</p>
            <p className="font-mono text-xs">{spread(o?.fqeHfrPx, o?.fqeSigmaLogHfr)}</p>
            {o?.fqeCalibrated != null && (
              <StatusChip level="standby" variant="outline" label={o.fqeCalibrated ? "Calibrated" : "Uncalibrated"} />
            )}
          </section>
        </div>
        <div className="text-xs text-fg-secondary">
          <p>FQE is shadow only and cannot control hardware.</p>
          {o?.fqePrototype && <p>Prototype · unqualified for the R50/Z114</p>}
          {o?.fqeModelVersion === "1.0.0" && <p>Reference weights are an untrained test fixture.</p>}
          {o?.fqeUnavailableReason && <p>{o.fqeUnavailableReason}</p>}
        </div>
        <Readings
          rows={{
            HFD: number(o?.hfdPx, " px"),
            ...(o?.fwhmPx != null ? { FWHM: number(o.fwhmPx, " px") } : {}),
            ...(o?.imageFwhmArcsec != null ? { "Image FWHM": number(o.imageFwhmArcsec, "″") } : {}),
            "Stars detected / used": o?.starCount != null ? o.starCount + " / " + (o.starCountUsed ?? "—") : null,
            Detection: o?.detectionMethod,
          }}
        />
      </div>
      <PanelHeader headingLevel={3} title="Frame statistics" />
      <div className="grid gap-1 px-2">
        <Readings
          rows={{
            "Background method": o?.background?.method,
            Background: bg?.text,
            "Sky background": number(o?.skyBackgroundAdu, " " + (o?.background?.units ?? "ADU")),
            "Background σ": noise?.text,
            "SNR proxy · median": number(o?.brightPixelSignificance),
            Saturation: gate === "not_performed" ? null : percent(o?.saturationFraction),
            "Saturation gate": gate?.replaceAll("_", " "),
            Trailing: number(o?.trailingSeverity),
            ...(o?.trailingAxis ? { Axis: o.trailingAxis } : {}),
            ...(o?.trailingDirectionPa != null ? { "Position angle": number(o.trailingDirectionPa, "°") } : {}),
            "Cloud probability": percent(o?.cloudProbability),
          }}
        />
        <p className="text-xs text-fg-secondary">Cloud estimate · classical heuristic · uncalibrated</p>
        {gate === "not_performed" && <p>No saturation point declared for this camera.</p>}
        {[...new Set([bg?.note, noise?.note, o?.trailingUnavailableReason, o?.cloudUnavailableReason])].map(
          (note) =>
            note && (
              <p className="text-xs text-fg-secondary" key={note}>
                {note}
              </p>
            ),
        )}
      </div>
      <details className="px-2">
        <summary className="cursor-pointer py-2">Details · star rejections and analysis</summary>
        <Readings
          rows={{
            Saturated: r?.saturated,
            "Edge truncated": r?.edge_truncated,
            "Low SNR": r?.low_snr,
            "Too few pixels": r?.too_few_pixels,
            Elongated: r?.elongated,
            Blended: r?.blended,
            "Invalid HFR": r?.invalid_hfr,
            "Masked support": r?.masked_support,
            Deblended: r?.deblended,
            "Invalid noise support": r?.invalid_noise_support,
            "σ(ln HFR)": o?.hfrLogSigma,
            "FQE σ(ln HFR)": o?.fqeSigmaLogHfr,
            "Observed at": o?.timestamp,
            "Rejection reasons": o?.rejectionReasons.join(", ") || null,
            "Analysis unavailable": o?.analysisUnavailableReason,
          }}
        />
        <p>Analysis descriptor</p>
        <pre className="whitespace-pre-wrap text-xs">
          {o?.analysisDescriptor ? JSON.stringify(o.analysisDescriptor, null, 2) : "—"}
        </pre>
      </details>
      {raw && o ? (
        <details className="px-2">
          <summary className="cursor-pointer py-2">Observation payload</summary>
          <pre className="whitespace-pre-wrap text-xs">{JSON.stringify(o, null, 2)}</pre>
        </details>
      ) : null}
      <PlateSolve />
    </div>
  );
}
