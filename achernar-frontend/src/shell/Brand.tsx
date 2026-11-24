/*
 * The Achernar mark and wordmark (plan 5.4 item 2): 14 px, weight 600. The
 * mark is a plain four-point star in currentColor, not decoration.
 */

import { Link } from "react-router-dom";
import { FOCUS_RING } from "@/components/instrument/tones";
import { cn } from "@/lib/utils";

export function AchernarMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" focusable="false" className={cn("shrink-0", className)}>
      <path d="M8 1 L9.4 6.6 L15 8 L9.4 9.4 L8 15 L6.6 9.4 L1 8 L6.6 6.6 Z" fill="currentColor" />
    </svg>
  );
}

export function Brand({ wordmarkClassName, className }: { wordmarkClassName?: string; className?: string }) {
  return (
    <Link
      to="/"
      aria-label="Achernar, home"
      data-slot="shell-brand"
      className={cn("inline-flex min-h-(--hit-min) shrink-0 items-center gap-1.5 rounded-sm px-1 text-md font-semibold text-fg", FOCUS_RING, className)}
    >
      <AchernarMark />
      <span aria-hidden="true" className={wordmarkClassName}>Achernar</span>
    </Link>
  );
}
