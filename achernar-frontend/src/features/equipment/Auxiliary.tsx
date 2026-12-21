import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { achernarApi } from "@/api/achernar";
import { formatTimestamp } from "@/lib/format";
import { epochMs } from "@/lib/status/statusView";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { FilterWheelBlock, GuidingBlock, EquipmentState, WeatherBlock } from "@/types/achernar";
import {
  ageText,
  num,
  yesNo,
  safetyView,
  weatherRows,
  guiderActionGates,
  guiderStateLabel,
  settleText,
} from "@/lib/equipmentView";
import { StatusChip } from "@/components/instrument";
import { Checkbox } from "@/components/ui/checkbox";
import { Action, GroupResult, Facts, Field, Section } from "./Controls";

export function FilterDetail({ wheel: w, busy }: { wheel: FilterWheelBlock; busy: boolean }) {
  const locked = w.moving || busy ? "Wait for the exposure or filter change to finish." : undefined;
  const slots = w.slots ?? [];
  return (
    <>
      <Section title="Filter wheel">
        <Facts
          rows={{
            "Reported filter": w.filter,
            "Reported slot": w.slot,
            "Verified slot": w.verified ? w.verified_slot : "Unverified",
            Moving: yesNo(w.moving),
            "Reading age": ageText(w.age_ms),
            "Focus offset": w.offset == null ? null : w.offset + " steps",
          }}
        />
      </Section>
      <GroupResult action="filter_wheel.change" target="filter_wheel" />
      <Section title="Slots">
        <p className="text-sm text-fg-secondary">
          Changing filters can move the focuser by the difference between offsets.
        </p>
        {slots.length === 0 && <p className="text-sm text-fg-secondary">The wheel reported no slots.</p>}
        {slots.map((slot) => {
          const current = slot.index === w.slot;
          return (
            <div
              className="flex min-w-0 flex-wrap items-center gap-2 border-b border-border-subtle py-2"
              key={slot.index}
            >
              <span className="me-auto">
                {slot.index} · {slot.name}
                {current && " · Current"}{" "}
                <span className="text-sm text-fg-secondary">
                  {" "}
                  · {slot.offset == null ? "Offset unknown" : slot.offset + " steps"}
                </span>
              </span>
              <Action
                action="filter_wheel.change"
                showStatus={false}
                reason={
                  locked ?? (current && w.verified === true ? "The current slot is already verified." : undefined)
                }
                label={(current ? "Re-verify " : "Change to ") + slot.name}
                payload={{ slot: slot.index }}
              />
            </div>
          );
        })}
        <Action
          action="filter_wheel.import_seed"
          label="Import TOML seeds"
          reason={locked}
          confirmation="Update this filter wheel profile with the configured names and offsets. Future changes may move the focuser."
        />
      </Section>
    </>
  );
}

export function GuiderDetail({ guider: g, busy }: { guider: GuidingBlock; busy: boolean }) {
  const gates = guiderActionGates(g);
  const [recalibrate, setRecalibrate] = useState(false),
    [ra, setRa] = useState(false),
    [amount, setAmount] = useState("");
  const n = Number(amount),
    hasAmount = !!amount.trim();
  const invalid = hasAmount && (!Number.isFinite(n) || n <= 0);
  const d = g.last_dither;
  return (
    <>
      <Section title="PHD2">
        <Facts
          rows={{
            Application: guiderStateLabel(g.state),
            Version: g.phd2_version,
            Profile: g.profile,
            "Guide camera": g.camera_name,
            Calibrated: yesNo(g.calibrated),
            "Pixel scale": num(g.pixel_scale, 3, "″/px"),
            "RMS · RA / Dec / total": [g.rms_ra_arcsec, g.rms_dec_arcsec, g.rms_total]
              .map((x) => num(x, 2, "″"))
              .join(" / "),
            "RMS · guide pixels": [g.rms_ra_px, g.rms_dec_px, g.rms_total_px].map((x) => num(x, 2)).join(" / "),
            "Guide steps": g.steps_n,
            "Last step · dx / dy": num(g.dx, 2, " px") + " / " + num(g.dy, 2, " px"),
            "Reading age": ageText(g.age_ms),
            SNR: num(g.snr),
            "Star mass": num(g.star_mass),
            HFD: num(g.hfd, 2, " px"),
            "Star locked": yesNo(g.settle?.star_locked),
            Settling:
              g.settling && g.settle
                ? num(g.settle.distance_px, 2, " px") +
                  " · " +
                  num(g.settle.time_s, 1) +
                  " / " +
                  num(g.settle.settle_time_s, 1, " s")
                : yesNo(g.settling),
            "Last dither": d
              ? num(d.dx, 2, " px") + " / " + num(d.dy, 2, " px") + " · " + settleText(d.settle_status)
              : null,
            "Dither time": d ? formatTimestamp(epochMs(d.at), "utc") : null,
          }}
        />
      </Section>
      <Section title="Guiding">
        <label className="flex items-center gap-2">
          <Checkbox checked={recalibrate} onCheckedChange={(v) => setRecalibrate(v === true)} />
          Recalibrate on start
        </label>
        <div className="flex flex-wrap gap-2">
          <Action action="guider.start" label="Start guiding" reason={gates.start.reason} payload={{ recalibrate }} />
          <Action action="guider.pause" label="Pause" reason={gates.pause.reason} payload={{ full: false }} />
          <Action action="guider.resume" label="Resume" reason={gates.resume.reason} />
        </div>
        <Field label="Dither amount (guide pixels)" placeholder="PHD2 default" value={amount} set={setAmount} />
        <label className="flex items-center gap-2">
          <Checkbox checked={ra} onCheckedChange={(v) => setRa(v === true)} />
          RA only
        </label>
        <Action
          action="guider.dither"
          label="Dither"
          payload={{ ...(hasAmount ? { amount_px: n } : {}), ra_only: ra }}
          reason={
            gates.dither.reason ??
            (invalid
              ? "Enter a positive amount."
              : busy || g.settling
                ? "Wait for exposure and settling to finish."
                : undefined)
          }
        />
      </Section>
    </>
  );
}

export function WeatherDetail({ weather: w }: { weather: WeatherBlock }) {
  return (
    <Section title="Observing conditions">
      {weatherRows(w).map((row) => (
        <div key={row.key} className="flex flex-wrap justify-between gap-2 border-b border-border-subtle py-1 text-sm">
          <span>{row.label}</span>
          <span className="font-mono">
            {row.state === "fresh" ? row.value : "—"} · {row.state} · {row.age}
          </span>
        </div>
      ))}
    </Section>
  );
}

export function SafetyDetail({ data }: { data: EquipmentState }) {
  const now = useStatusStore((s) => s.now);
  const query = useQuery({
    queryKey: ["safety", data.daemon_id, data.hardware_id, data.safety_monitor?.connection_id],
    queryFn: () => achernarApi.getSafety(),
    refetchInterval: 3000,
    retry: false,
  });
  const summary = !query.isError && now - query.dataUpdatedAt <= 9000 ? query.data : undefined;
  const m = data.safety_monitor ?? summary?.monitor;
  const gate = data.safety?.state ?? summary?.state;
  const view = safetyView(gate, m);
  return (
    <Section title="Safety supervisor">
      <StatusChip
        variant="banner"
        label={view.label}
        level={
          view.tone === "good"
            ? "normal"
            : view.tone === "bad"
              ? "critical"
              : gate === "none"
                ? "not-configured"
                : "caution"
        }
      />
      <p>{view.detail}</p>
      {query.isError && <p className="text-sm text-fg-secondary">Policy details unavailable · {query.error.message}</p>}
      <Facts
        rows={{
          Monitor: m?.name,
          Level: m?.level,
          "Is safe": yesNo(m?.is_safe),
          "Reading state": m?.reading?.state,
          "Reading age": ageText(m?.reading?.age_ms ?? m?.age_ms),
          "Supervisor gate": gate,
          "Unsafe policy": summary?.on_unsafe,
          "Policy running": yesNo(summary?.policy_running),
          "Resume blocks": data.resume_blocks?.length ?? summary?.resume_blocks?.length,
        }}
      />
    </Section>
  );
}
