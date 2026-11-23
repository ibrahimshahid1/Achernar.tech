/** Review-state glyphs, drawn by the shared instrument StatusGlyph (redesign plan 4.2); always next to a text label. */
import type { ReactNode } from "react";
import { StatusGlyph as InstrumentGlyph } from "@/components/instrument/StatusGlyph";
import type { StatusLevel } from "@/lib/status/vocabulary";

export type GlyphKind = "off" | "normal" | "active" | "caution" | "serious" | "rejected";

/*
 * "rejected" is a reviewer's decision, not a severity: it borrows the Ban
 * glyph of the Unsupported qualifier so it never reads as a fault, and the
 * "Rejected" label carries the meaning.
 */
const LEVEL: Record<GlyphKind, StatusLevel> = {
  off: "off",
  normal: "normal",
  active: "active",
  caution: "caution",
  serious: "serious",
  rejected: "unsupported",
};

export function StatusGlyph({ kind }: { kind: GlyphKind }) {
  return <InstrumentGlyph level={LEVEL[kind]} />;
}

export function Status({ kind, children }: { kind: GlyphKind; children: ReactNode }) {
  return (
    <span className="inline-flex min-w-0 items-center gap-1.5">
      <StatusGlyph kind={kind} />
      <span className="truncate">{children}</span>
    </span>
  );
}
