import { evaluateRb2 } from "@/components/focus/rb2";
import { StatusChip } from "@/components/instrument/StatusChip";
import { mapRb2Criterion } from "@/lib/status/mapRb2";
import { isActiveFocusState, representativeFocusSamples, type FocusRunSnapshot } from "./focusRunModel";

export function FocusAcceptanceList({ run }: { run: FocusRunSnapshot }) {
  const active = isActiveFocusState(run.state);
  const samples = representativeFocusSamples(run.samples);
  const verdict = evaluateRb2(samples, active ? "running" : run.state);
  const positions = new Set(run.sweepPositions);
  const measured = new Set(samples.map((sample) => sample.position));
  const incomplete = !active && (
    positions.size < 3 || [...positions].some((position) => !measured.has(position))
  );
  if (incomplete) {
    return <p className="text-sm text-fg-secondary">RB-2 acceptance pending · incomplete measured sweep.</p>;
  }
  return (
    <section className="grid gap-1 text-sm" aria-label="RB-2 acceptance">
      <p className="font-medium">RB-2 acceptance{verdict.provisional ? " · provisional" : ""}</p>
      <p className="text-xs text-fg-secondary">Based on median HFR at each measured position.</p>
      <ul className="grid gap-1">
        {verdict.criteria.map((criterion) => {
          const view = mapRb2Criterion(criterion.state, verdict.provisional);
          return (
            <li key={criterion.label}>
              <StatusChip level={view.level} label={view.label} detail={criterion.label} />
              <p className="pl-5 text-xs text-fg-secondary">{criterion.detail}</p>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
