/*
 * RB-2 acceptance (redesign plan 4.3, RB-2 row; `components/focus/rb2.ts`).
 *
 * "Pending" means not yet determinable, never a soft failure. While the sweep
 * is collecting, every verdict carries the provisional tag.
 */

import type { CriterionState, Rb2Verdict } from "@/components/focus/rb2";
import type { StatusView } from "./statusView";

function view(state: CriterionState): StatusView {
  switch (state) {
    case "pass":
      return { level: "normal", label: "Pass" };
    case "fail":
      return { level: "serious", label: "Fail" };
    case "pending":
      return { level: "unknown", label: "Pending: not yet determinable" };
  }
}

/** One criterion. */
export function mapRb2Criterion(state: CriterionState, provisional: boolean): StatusView {
  return provisional ? { ...view(state), provisional: true } : view(state);
}

/** The whole verdict: any fail fails it, all pass passes it, otherwise pending. */
export function mapRb2Verdict(verdict: Pick<Rb2Verdict, "criteria" | "provisional">): StatusView {
  const states = verdict.criteria.map((criterion) => criterion.state);
  const overall: CriterionState = states.includes("fail")
    ? "fail"
    : states.length > 0 && states.every((state) => state === "pass")
      ? "pass"
      : "pending";
  return mapRb2Criterion(overall, verdict.provisional);
}
