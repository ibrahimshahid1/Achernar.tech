/** How a record's review state reads in the sample list. */
import type { SampleState, SampleSummary } from "./api";
import type { GlyphKind } from "./StatusGlyph";

export function sampleStatus(sample: SampleSummary): { kind: GlyphKind; label: string } {
  if (sample.state === "reviewed") {
    return sample.sealed_files_intact === false
      ? { kind: "caution", label: "Sealed · files changed" }
      : { kind: "normal", label: "Sealed" };
  }
  if (sample.state === "rejected") {
    return sample.sealed_files_intact === false
      ? { kind: "caution", label: "Rejected · files changed" }
      : { kind: "rejected", label: "Rejected" };
  }
  const { labelled_pixels: labelled, region_pixels: region } = sample.progress;
  if (labelled === null || region === null) return { kind: "serious", label: "Files unreadable" };
  if (labelled > 0 || region > 0) return { kind: "active", label: "Draft saved" };
  return { kind: "off", label: "Not started" };
}

export type ListFilter = "all" | SampleState;

export function filterSamples(samples: SampleSummary[], filter: ListFilter): SampleSummary[] {
  return filter === "all" ? samples : samples.filter((s) => s.state === filter);
}

export function countStates(samples: SampleSummary[]): Record<SampleState, number> {
  const counts: Record<SampleState, number> = { remaining: 0, reviewed: 0, rejected: 0 };
  for (const s of samples) counts[s.state]++;
  return counts;
}

/** The next remaining sample after `currentId` (wrapping), or null when none remain. */
export function nextRemaining(samples: SampleSummary[], currentId: string | null): string | null {
  const start = currentId ? samples.findIndex((s) => s.sample_id === currentId) : -1;
  for (let k = 1; k <= samples.length; k++) {
    const s = samples[(start + k + samples.length) % samples.length];
    if (s.state === "remaining" && s.sample_id !== currentId) return s.sample_id;
  }
  return null;
}

/** "review-007-0913d47893c2" -> "007". */
export function shortIndex(sampleId: string): string {
  return /^review-(\d+)-/.exec(sampleId)?.[1] ?? sampleId;
}
