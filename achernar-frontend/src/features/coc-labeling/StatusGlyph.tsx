/** Severity glyphs from redesign plan 4.2; always shown next to a text label. */
import type { ReactNode } from "react";
import { Ban } from "lucide-react";

export type GlyphKind = "off" | "normal" | "active" | "caution" | "serious" | "rejected";

const COLOR: Record<GlyphKind, string> = {
  off: "text-status-off",
  normal: "text-status-normal",
  active: "text-status-active",
  caution: "text-status-caution",
  serious: "text-status-serious",
  rejected: "text-fg-secondary",
};

export function StatusGlyph({ kind }: { kind: GlyphKind }) {
  if (kind === "rejected") return <Ban aria-hidden className={`size-3 shrink-0 ${COLOR[kind]}`} strokeWidth={2} />;
  return (
    <svg aria-hidden viewBox="0 0 12 12" className={`size-3 shrink-0 ${COLOR[kind]}`} fill="currentColor">
      {kind === "off" && <circle cx="6" cy="6" r="2.5" />}
      {kind === "normal" && <circle cx="6" cy="6" r="5" />}
      {kind === "active" && (
        <>
          <circle cx="6" cy="6" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <path d="M6 1.5 A4.5 4.5 0 0 0 6 10.5 Z" />
        </>
      )}
      {kind === "caution" && <rect x="1.5" y="1.5" width="9" height="9" />}
      {kind === "serious" && <path d="M6 0.5 L11.5 6 L6 11.5 L0.5 6 Z" />}
    </svg>
  );
}

export function Status({ kind, children }: { kind: GlyphKind; children: ReactNode }) {
  return (
    <span className="inline-flex min-w-0 items-center gap-1.5">
      <StatusGlyph kind={kind} />
      <span className="truncate">{children}</span>
    </span>
  );
}
