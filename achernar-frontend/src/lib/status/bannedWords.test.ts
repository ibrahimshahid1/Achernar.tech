/*
 * Plan 4.4: nominal, running, streaming, online, offline, active, ready and
 * OK are never a label on their own. Every mapper is driven through every
 * enum value it accepts, plus the edge flags, and no label may be one of
 * those words. "nominal" is retired outright (plan 4.3).
 */

import { describe, expect, it } from "vitest";
import type { DiscoveryProbe } from "@/api/achernar";
import type { CriterionState } from "@/components/focus/rb2";
import type { GuiderAppState, LinkState } from "@/types/achernar";
import { mapAuxiliaryProbe, mapCameraProbe } from "./mapDiscovery";
import { mapCameraActivity, mapCameraDevice, mapLiveViewFlag, mapSimulator, type CameraActivity } from "./mapCamera";
import { mapCocStatus } from "./mapCoc";
import { mapDaemonLink } from "./mapLink";
import { mapDeviceHealth, mapDeviceLink } from "./mapDeviceLink";
import { mapDrift, mapDriftAdvice } from "./mapDrift";
import { DAEMON_FOCUS_RUN_STATES, LEGACY_FOCUS_RUN_STATES, mapFocusRun } from "./mapFocusRun";
import { mapGuider } from "./mapGuider";
import { mapMountPark, mapMountTracking } from "./mapMount";
import { mapObservation, OBSERVATION_STATUSES } from "./mapObservation";
import { mapPreview, type PreviewStreamState } from "./mapPreview";
import { mapRb2Criterion } from "./mapRb2";
import { BANNED_BARE_WORDS, isBannedBareLabel, statusText, type StatusView } from "./statusView";

const NOW = 1_800_000_000_000;
const ACTIVITIES: CameraActivity[] = [
  "disconnected", "connecting", "idle", "streaming", "exposing", "downloading", "processing", "disconnecting", "error",
];
const LINK_STATES: (LinkState | null)[] = ["connecting", "ready", "degraded", "lost", "disconnected", null];
const BOOLS = [true, false, null, undefined] as const;
const FLAGS = [true, false] as const;

function everyView(): StatusView[] {
  const views: (StatusView | null)[] = [];
  for (const activity of ACTIVITIES) {
    for (const connection_id of ["c1", null]) {
      for (const last_error of ["boom", null]) {
        views.push(mapCameraActivity({ activity, connection_id, last_error, progress: 0.3 }, { exposureSeconds: 120 }));
        for (const connected of FLAGS) {
          views.push(mapCameraDevice({ connected, connection_id, last_error, status: activity, cooling: false, temperature: null }));
        }
      }
    }
  }
  views.push(mapCameraDevice(null, { wasConnected: true }), mapCameraDevice(null, { wasConnected: false }));
  for (const flag of BOOLS) views.push(mapLiveViewFlag(flag), mapMountTracking(flag), mapMountPark(flag));
  views.push(mapSimulator("sim"));

  for (const state of ["idle", "connecting", "waiting", "live", "error"] as PreviewStreamState[]) {
    for (const lastFrameAt of [NOW - 500, NOW - 9_000, null]) {
      views.push(mapPreview({ state, now: NOW, lastFrameAt, fps: 12.5, message: "x" }));
    }
  }

  for (const lastFreshAt of [NOW - 400, NOW - 6_000, null]) {
    for (const fresh of FLAGS) {
      for (const failed of FLAGS) {
        for (const activeAtLoss of ["exposure", null]) views.push(mapDaemonLink({ now: NOW, lastFreshAt, fresh, failed, activeAtLoss }));
      }
    }
  }

  for (const state of LINK_STATES) {
    for (const connected of FLAGS) {
      for (const last_error of ["timed out", null]) {
        for (const wasConnected of FLAGS) {
          const context = { wasConnected, activeAs: "moving", deviceLabel: "Focuser" };
          const health = { connected, status: connected ? "connected" : "disconnected", state, last_error };
          views.push(mapDeviceHealth(health, context), mapDeviceHealth(health, { wasConnected }));
          for (const online of FLAGS) views.push(mapDeviceLink({ online, connected, state, health }, context));
        }
      }
    }
  }
  views.push(mapDeviceHealth(null, { wasConnected: false }));

  for (const status of ["found", "empty", "not_compiled", "failed", "timeout", "skipped"] as DiscoveryProbe["status"][]) {
    views.push(mapCameraProbe({ status, device_count: 1, detail: "d" }), mapCameraProbe({ status, device_count: 0 }));
  }
  for (const status of ["reported", "empty", "failed", "manual_required", "unavailable", "other"]) {
    for (const driver_id of ["alpaca", "phd2"]) views.push(mapAuxiliaryProbe({ status, driver_id }));
  }

  for (const state of [...DAEMON_FOCUS_RUN_STATES, ...LEGACY_FOCUS_RUN_STATES, null, "Weird"]) {
    views.push(mapFocusRun({ state, sweep: { done: 2, total: 9 }, reason: "r", startedAt: NOW - 1_000, now: NOW }));
    views.push(mapFocusRun({ state }));
  }
  views.push(mapFocusRun({ state: "Idle", statusBlocked: true }));

  for (const state of ["pass", "fail", "pending"] as CriterionState[]) {
    for (const provisional of FLAGS) views.push(mapRb2Criterion(state, provisional));
  }

  for (const status of ["ready", "disabled", "waiting_for_frame", "unavailable", "other"]) {
    for (const reason of ["why", null]) views.push(mapCocStatus({ status, reason }));
  }

  for (const status of [...OBSERVATION_STATUSES, null, "Other"]) {
    views.push(mapObservation({ status, starCount: 3, starCountUsed: 2, reason: "r" }), mapObservation({ status }));
  }

  for (const status of ["disabled", "uninitialized", "unavailable", "ok", "other"]) {
    views.push(mapDrift({ status, detail: "d", update_count: 3 }));
    for (const refocus_recommended of BOOLS) {
      for (const advice of [{ status: "available" as const }, { status: "threshold_unknown" as const }, null]) {
        views.push(mapDriftAdvice({ status, advice, refocus_recommended }));
      }
    }
  }

  const guiderStates: (GuiderAppState | null)[] = [
    "stopped", "selected", "calibrating", "guiding", "lost_lock", "paused", "looping", "unknown", null,
  ];
  for (const state of guiderStates) views.push(mapGuider({ connected: true, state }));
  views.push(mapGuider(null), mapGuider({ connected: false }));

  return views.filter((view): view is StatusView => view !== null);
}

describe("banned bare words (plan 4.4)", () => {
  const views = everyView();

  it("drives every mapper", () => {
    expect(views.length).toBeGreaterThan(300);
  });

  it.each(BANNED_BARE_WORDS.map((word) => [word]))("no label is just %j", (word) => {
    for (const view of views) {
      expect(view.label.trim().toLowerCase()).not.toBe(word);
      expect(statusText(view, NOW).trim().toLowerCase()).not.toBe(word);
    }
  });

  it("no label is banned and none says nominal", () => {
    for (const view of views) {
      expect(isBannedBareLabel(view.label), view.label).toBe(false);
      expect(view.label.toLowerCase()).not.toContain("nominal");
    }
  });

  it("Critical appears only for a loss during activity (plan 4.2 rule 4)", () => {
    for (const view of views.filter((v) => v.level === "critical")) {
      expect(view.label).toMatch(/lost (during|while)/i);
    }
  });
});
