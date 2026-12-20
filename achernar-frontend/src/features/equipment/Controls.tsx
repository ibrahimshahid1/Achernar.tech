import type { ReactNode } from "react";
import { CommandButton, type CommandButtonProps } from "@/components/instrument";
import { Input } from "@/components/ui/input";
import { Select, SelectTrigger, SelectValue, SelectItem, SelectContent } from "@/components/ui/select";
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
export function Action({ reason, ...props }: CommandButtonProps & { reason?: string }) {
  const ctx = useCapabilityContext();
  const gate = commandGate(ctx, props.action);
  return <CommandButton {...props} capability={!gate.ok ? gate : reason ? { ok: false, reason } : props.capability} />;
}
