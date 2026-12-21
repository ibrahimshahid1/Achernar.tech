import type { ReactNode } from "react";

export function Facts({ items }: { items: Readonly<Record<string, ReactNode>> }) {
  return (
    <dl className="grid min-w-0 grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-x-3 gap-y-1 text-sm sm:grid-cols-[minmax(0,1fr)_minmax(0,3fr)]">
      {Object.entries(items).map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-fg-secondary wrap-anywhere">{label}</dt>
          <dd className="font-mono tabular-nums wrap-anywhere">{value ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}
