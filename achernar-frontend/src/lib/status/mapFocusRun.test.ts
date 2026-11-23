import { describe, expect, it } from "vitest";
import { evaluateRb2 } from "@/components/focus/rb2";
import {
  DAEMON_FOCUS_RUN_STATES,
  isFocusRunActive,
  LEGACY_FOCUS_RUN_STATES,
  mapFocusRun,
  rb2RunState,
  type FocusRunInput,
} from "./mapFocusRun";
import { chip } from "./testing";

const NOW = 1_800_000_000_000;

describe("focus run state (plan 4.3, focus run row)", () => {
  it.each<[string, FocusRunInput, string, string]>([
    ["Idle", { state: "Idle" }, "standby", "Idle"],
    ["Initializing", { state: "Initializing" }, "active", "Initializing"],
    ["Sweeping n/N", { state: "Sweeping", sweep: { done: 5, total: 9 } }, "active", "Sweeping 5/9"],
    ["Sweeping, progress unknown", { state: "Sweeping" }, "active", "Sweeping"],
    ["Measuring", { state: "Measuring" }, "active", "Measuring"],
    ["Evaluating", { state: "Evaluating" }, "active", "Evaluating fit"],
    ["Moving (between sweep positions in the daemon)", { state: "Moving" }, "active", "Moving to next position"],
    ["Settling", { state: "Settling" }, "active", "Settling"],
    ["Converged", { state: "Converged" }, "normal", "Converged"],
    ["Failed", { state: "Failed", reason: "No bracketed focus curve met the minimum fit confidence 0.80" }, "serious", "Failed: No bracketed focus curve met the minimum fit confidence 0.80"],
    ["Failed without a reason", { state: "Failed" }, "serious", "Failed"],
    ["Aborted", { state: "Aborted" }, "caution", "Aborted"],
    ["legacy idle", { state: "idle" }, "standby", "Idle"],
    ["legacy running", { state: "running", startedAt: NOW - 134_000, now: NOW }, "active", "Autofocus running · 02:14"],
    ["legacy running, no clock", { state: "running" }, "active", "Autofocus running"],
    ["legacy converged", { state: "converged" }, "normal", "Converged"],
    ["legacy failed", { state: "failed", reason: "focus_unqualified" }, "serious", "Failed: focus_unqualified"],
    ["status blocked (S14)", { state: "Idle", statusBlocked: true }, "unknown", "A sweep may be running (focus status is blocked during sweeps)"],
    ["no state", { state: null }, "unknown", "Focus state unknown"],
    ["unrecognised", { state: "Calibrating" }, "unknown", "Focus state not recognised: Calibrating"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapFocusRun(input))).toEqual([level, text]);
  });

  it("maps every daemon and legacy state to a known label", () => {
    for (const state of [...DAEMON_FOCUS_RUN_STATES, ...LEGACY_FOCUS_RUN_STATES]) {
      expect(mapFocusRun({ state }).label).not.toMatch(/not recognised|unknown/i);
    }
  });

  it("hands evaluateRb2 'running' for every non-terminal state", () => {
    const active = ["Initializing", "Sweeping", "Measuring", "Evaluating", "Moving", "Settling", "running"];
    for (const state of active) {
      expect(isFocusRunActive(state)).toBe(true);
      expect(rb2RunState(state)).toBe("running");
      expect(evaluateRb2([], rb2RunState(state)).provisional).toBe(true);
    }
    for (const state of ["Idle", "Converged", "Failed", "Aborted", "idle", "converged", "failed", null]) {
      expect(isFocusRunActive(state)).toBe(false);
      expect(evaluateRb2([], rb2RunState(state)).provisional).toBe(false);
    }
  });
});
