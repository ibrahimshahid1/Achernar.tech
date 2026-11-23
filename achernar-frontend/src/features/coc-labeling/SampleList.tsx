/** The packet's records with their review state: sealed, rejected or remaining. */
import { useState } from "react";
import type { SampleSummary } from "./api";
import { ToggleButton } from "./controls";
import { countStates, filterSamples, sampleStatus, shortIndex, type ListFilter } from "./sampleStatus";
import { Status } from "./StatusGlyph";

interface Props {
  samples: SampleSummary[];
  selectedId: string | null;
  dirtyId: string | null;
  onSelect: (sampleId: string) => void;
}

export function SampleList({ samples, selectedId, dirtyId, onSelect }: Props) {
  const [filter, setFilter] = useState<ListFilter>("all");
  const counts = countStates(samples);
  const shown = filterSamples(samples, filter);
  const filters: { id: ListFilter; label: string }[] = [
    { id: "all", label: `All ${samples.length}` },
    { id: "remaining", label: `Remaining ${counts.remaining}` },
    { id: "reviewed", label: `Sealed ${counts.reviewed}` },
    { id: "rejected", label: `Rejected ${counts.rejected}` },
  ];
  return (
    <nav aria-label="Samples" className="flex min-h-0 flex-col border-r border-border bg-surface-1">
      <div className="flex flex-wrap gap-1 border-b border-border p-2" role="group" aria-label="Filter samples">
        {filters.map((f) => (
          <ToggleButton key={f.id} pressed={filter === f.id} onClick={() => setFilter(f.id)} className="h-6 px-1.5 text-sm">
            {f.label}
          </ToggleButton>
        ))}
      </div>
      <ol className="min-h-0 flex-1 overflow-y-auto">
        {shown.map((sample) => {
          const status = sampleStatus(sample);
          const selected = sample.sample_id === selectedId;
          return (
            <li key={sample.sample_id}>
              <button type="button" onClick={() => onSelect(sample.sample_id)} aria-current={selected ? "true" : undefined}
                className={`flex w-full flex-col gap-0.5 border-b border-border-subtle border-l-2 px-2 py-1.5 text-left text-sm
                  ${selected ? "border-l-link bg-surface-3" : "border-l-transparent hover:bg-surface-2"}`}>
                <span className="flex items-center justify-between gap-2">
                  <span className="font-mono text-fg">{shortIndex(sample.sample_id)}</span>
                  <span className="truncate text-fg-tertiary">{sample.filename}</span>
                </span>
                <span className="flex items-center justify-between gap-2 text-fg-secondary">
                  <Status kind={status.kind}>{status.label}</Status>
                  {sample.sample_id === dirtyId && <span className="text-status-caution">Unsaved</span>}
                </span>
              </button>
            </li>
          );
        })}
        {shown.length === 0 && <li className="p-3 text-sm text-fg-tertiary">No samples in this group.</li>}
      </ol>
    </nav>
  );
}
