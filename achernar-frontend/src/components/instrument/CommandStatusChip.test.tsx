// @vitest-environment jsdom
import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { createRecord, reduce, type CommandRecord, type LifecycleEvent } from "@/lib/commands/lifecycle";
import { CommandStatusChip } from "./CommandStatusChip";

afterEach(cleanup);

const T0 = Date.UTC(2026, 10, 23, 22, 0, 0);

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

function record(events: Array<DistributiveOmit<LifecycleEvent, "at"> & { at?: number }>, patch: Partial<Parameters<typeof createRecord>[0]> = {}): CommandRecord {
  let r = createRecord({ id: "cmd-1", action: "camera.set_parameter", target: "camera:iso", subject: "ISO 800", at: T0, ...patch });
  r = reduce(r, { type: "request", at: T0 });
  for (const event of events) r = reduce(r, { at: T0 + 1000, ...event } as LifecycleEvent);
  return r;
}

const plain = (text: string | null | undefined) => (text ?? "").replace(/[\u00A0\u202F]/g, " ");
const part = (slot: string) => plain(document.querySelector(`[data-slot="${slot}"]`)?.textContent);

describe("CommandStatusChip", () => {
  it("shows the request and a static Working… timer while in flight", () => {
    render(<CommandStatusChip record={record([])} now={T0 + 12_000} />);
    expect(part("status-chip")).toBe("Requested ISO 800…");
    expect(part("working")).toBe("Working… 00:12");
    expect(document.querySelector('[data-slot="status-chip"]')?.getAttribute("data-level")).toBe("active");
  });

  it("shows a capture's progress label while it waits for the bundle", () => {
    const r = record([{ type: "progress", progress: { label: "Exposing · est. 42 of 120 s", fraction: 0.35, estimate: true } }], {
      action: "camera.capture", target: "camera", subject: null,
    });
    render(<CommandStatusChip record={r} now={T0 + 42_000} />);
    expect(part("status-chip")).toBe("Exposing · est. 42 of 120 s");
    expect(part("working")).toBe("Working… 00:42");
  });

  it("shows a refusal's code, then the plain-language line and the daemon's text verbatim", () => {
    const r = record([{
      type: "outcome",
      classification: {
        state: "rejected",
        error: { code: "camera_busy", message: "camera is busy capturing", plain: "Camera busy with another operation", status: 409, transport: "direct" },
      },
    }]);
    render(<CommandStatusChip record={r} />);
    expect(part("status-chip")).toBe("Rejected: camera_busy");
    expect(part("command-plain")).toBe("Camera busy with another operation");
    expect(part("command-detail")).toBe("camera is busy capturing");
    expect(document.querySelector('[data-slot="working"]')).toBeNull();
    expect(document.querySelector('[data-slot="status-chip"]')?.getAttribute("data-level")).toBe("serious");
  });

  it("shows Applied X (asked Y) in Caution", () => {
    const r = record([
      { type: "outcome", classification: { state: "accepted", payload: {} } },
      { type: "verdict", verdict: { kind: "applied-differently", label: "Applied 248 (asked 250)" } },
    ]);
    render(<CommandStatusChip record={r} />);
    expect(part("status-chip")).toBe("Applied 248 (asked 250)");
    expect(document.querySelector('[data-slot="status-chip"]')?.getAttribute("data-level")).toBe("caution");
  });

  it("shows Verified · late with what was seen", () => {
    const r = record([
      { type: "outcome", classification: { state: "indeterminate", reason: "relay-lost-reply", error: { code: null, message: "Local daemon is not reachable from Django.", plain: null, status: 503, transport: "relay" } } },
      { type: "late-verified", label: "Verified · late · Connected" },
    ], { action: "equipment.connect", target: "camera", lateVerifiable: true, subject: null });
    render(<CommandStatusChip record={r} />);
    expect(part("status-chip")).toBe("Verified · late");
    expect(part("command-detail")).toBe("Verified · late · Connected");
  });

  it("names an Indeterminate outcome and keeps the relay's text", () => {
    const r = record([
      { type: "outcome", classification: { state: "indeterminate", reason: "relay-lost-reply", error: { code: null, message: "Local daemon is not reachable from Django.", plain: null, status: 503, transport: "relay" } } },
    ], { action: "equipment.connect", target: "camera", lateVerifiable: true, subject: null });
    render(<CommandStatusChip record={r} now={T0 + 2000} />);
    expect(part("status-chip")).toBe("The relay lost the reply; the command may still be running. Watching device state.");
    expect(part("command-detail")).toBe("Local daemon is not reachable from Django.");
  });
});
