import { useState, type ReactNode } from "react";
import { CommandButton, CommandStatusChip, latestRecord, type CommandButtonProps } from "@/components/instrument";
import { Input } from "@/components/ui/input";
import { Select, SelectTrigger, SelectValue, SelectItem, SelectContent } from "@/components/ui/select";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { commandGate } from "@/lib/capabilities";
import { useCapabilityContext } from "@/lib/useCapabilityContext";

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grid min-w-0 gap-2 border-t border-border-subtle py-3">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-fg-tertiary">{title}</h3>
      {children}
    </section>
  );
}
export function Facts({ rows }: { rows: Record<string, ReactNode> }) {
  return (
    <dl className="grid min-w-0 grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-x-3 gap-y-1 text-sm">
      {Object.entries(rows).map(([k, v]) => (
        <div className="contents" key={k}>
          <dt className="text-fg-secondary">{k}</dt>
          <dd className="text-end font-mono tabular-nums wrap-anywhere">{v ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}
export function Field({
  label,
  value,
  set,
  placeholder,
}: {
  label: string;
  value: string;
  set: (s: string) => void;
  placeholder?: string;
}) {
  return (
    <label className="grid min-w-0 gap-1 text-sm text-fg-secondary">
      {label}
      <Input value={value} placeholder={placeholder} onChange={(e) => set(e.target.value)} />
    </label>
  );
}
export function Choice({
  label,
  value,
  set,
  options,
}: {
  label: string;
  value: string;
  set: (s: string) => void;
  options: Record<string, string>;
}) {
  return (
    <div className="grid min-w-0 gap-1 text-sm text-fg-secondary">
      {label}
      <Select value={value} onValueChange={set}>
        <SelectTrigger className="w-full" aria-label={label}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {Object.entries(options).map(([k, v]) => (
            <SelectItem key={k} value={k}>
              {v}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
/** A single outcome for actions with several payload choices (e.g. slots). */
export function GroupResult({ action, target }: { action: string; target: string }) {
  const [since] = useState(() => Date.now());
  const record = useCommandStore((s) => latestRecord(s, [action], target, since));
  return record ? <CommandStatusChip record={record} /> : null;
}
export function Action({ reason, ...props }: CommandButtonProps & { reason?: string }) {
  const ctx = useCapabilityContext();
  const gate = commandGate(ctx, props.action);
  // If the driver later changes a switch independently (e.g. the mount
  // stops tracking at a limit), retire the old successful switch readback.
  const switchRecord = useCommandStore((s) =>
    props.action === "mount.set_tracking" || props.action === "focuser.set_tempcomp"
      ? latestRecord(s, [props.action], props.action.split(".")[0], 0)
      : null,
  );
  const current = props.action === "mount.set_tracking" ? ctx.status?.mount?.tracking : ctx.status?.focuser?.temp_comp;
  const outdated = switchRecord?.state === "verified" && switchRecord.payload.enabled !== current;
  const changing = ctx.status?.busy?.filter_changing || ctx.inFlight.some((c) => c.action === "filter_wheel.change");
  const held = changing && /^(guider|focuser|filter_wheel)\./.test(props.action);
  const disabled = held ? "Filter change in progress. Wait for the focuser and guider to settle." : reason;
  return (
    <CommandButton
      {...props}
      showStatus={outdated ? false : props.showStatus}
      capability={!gate.ok ? gate : disabled ? { ok: false, reason: disabled } : props.capability}
    />
  );
}
