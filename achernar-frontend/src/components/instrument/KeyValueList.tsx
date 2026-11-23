/*
 * KeyValueList (redesign plan 7.2, 3.8, 3.9).
 *
 * A <dl> of rows with border-subtle hairlines (it sits on surface-1). Rows are
 * 24 px when dense, otherwise the density row height (--row-h: 28 px, 44 px
 * on coarse pointers). The list is its own size container: at 360 px or wider
 * the key and value sit in two columns, value right-aligned; narrower, the
 * value stacks under its key so nothing is truncated (title= is banned).
 */

import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export interface KeyValueRow {
  /** React key. Defaults to the row index. */
  id?: string;
  key: ReactNode;
  value: ReactNode;
  /** Visible explanation under the row in fg-tertiary (never a tooltip). */
  hint?: ReactNode;
}

export interface KeyValueListProps {
  rows: readonly KeyValueRow[];
  dense?: boolean;
  className?: string;
  "aria-label"?: string;
}

export function KeyValueList({ rows, dense = false, className, "aria-label": ariaLabel }: KeyValueListProps) {
  return (
    <dl data-slot="key-value-list" aria-label={ariaLabel} className={cn("@container text-sm", className)}>
      {rows.map((row, i) => (
        <div
          key={row.id ?? i}
          data-slot="key-value-row"
          className={cn(
            "grid grid-cols-1 content-center gap-x-3 border-b border-border-subtle px-2 py-0.5 last:border-b-0",
            "@min-[360px]:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] @min-[360px]:items-baseline",
            dense ? "min-h-6" : "min-h-(--row-h)",
          )}
        >
          <dt className="min-w-0 text-fg-secondary">{row.key}</dt>
          <dd className="min-w-0 text-fg @min-[360px]:text-right">{row.value}</dd>
          {row.hint !== undefined && row.hint !== null ? (
            <dd className="col-span-full text-xs text-fg-tertiary @min-[360px]:text-right">{row.hint}</dd>
          ) : null}
        </div>
      ))}
    </dl>
  );
}
