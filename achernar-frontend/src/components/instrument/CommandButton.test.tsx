// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { REASONS } from "@/lib/capabilities";
import { commandStore, type CommandRecord } from "@/lib/commands/lifecycle";
import { runAction, type RunHandle } from "@/lib/commands/runner";
import { CommandButton } from "./CommandButton";

vi.mock("@/lib/commands/runner", () => ({ runAction: vi.fn() }));

const run = vi.mocked(runAction);
const plain = (text: string | null | undefined) => (text ?? "").replace(/[\u00A0\u202F]/g, " ");

/** Begins a record in the app's store, as the runner would, and returns its handle. */
function begin(action: string, target: string, confirmed = false): RunHandle {
  const begun = commandStore.getState().begin({ action, target, confirmed, abortClass: action.endsWith(".abort") });
  if (!begun.ok) return begun;
  return { ok: true, id: begun.id, done: new Promise<CommandRecord>(() => {}) };
}

function reject(id: string) {
  act(() => {
    commandStore.getState().dispatch(id, {
      type: "outcome",
      classification: {
        state: "rejected",
        error: { code: "camera_busy", message: "camera is busy", plain: "Camera busy with another operation", status: 409, transport: "direct" },
      },
    });
  });
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date"] });
  vi.setSystemTime(new Date("2026-11-23T22:00:00Z"));
  run.mockReset();
  commandStore.setState({ records: {}, order: [], activity: [] });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("CommandButton", () => {
  it("is disabled with its capability's reason as visible text", () => {
    render(<CommandButton action="camera.capture" label="Capture" capability={{ ok: false, reason: REASONS.noLink }} />);
    const button = screen.getByRole("button", { name: "Capture" });
    expect(button).toHaveProperty("disabled", true);
    expect(screen.getByText("No daemon link").id).toBe(button.getAttribute("aria-describedby"));
    fireEvent.click(button);
    expect(run).not.toHaveBeenCalled();
    expect(document.querySelector("[title]")).toBeNull();
  });

  it("runs the action with its payload and shows Working… until the outcome, then the outcome", () => {
    run.mockImplementation((action, options) => begin(action, `camera:${String(options?.payload?.name)}`));
    render(<CommandButton action="camera.set_parameter" label="Apply" payload={{ name: "iso", value: 3 }} getOptions={() => ({ subject: "ISO 400" })} />);

    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    expect(run).toHaveBeenCalledWith("camera.set_parameter", { subject: "ISO 400", payload: { name: "iso", value: 3 }, confirmed: false });
    act(() => {
      vi.advanceTimersByTime(3000);
    });
    expect(plain(document.querySelector('[data-slot="working"]')?.textContent)).toBe("Working… 00:03");
    // The same action and target is blocked while in flight (rule 2).
    expect(screen.getByRole("button", { name: "Apply" })).toHaveProperty("disabled", true);
    expect(screen.getByText(REASONS.duplicate)).not.toBeNull();

    reject(commandStore.getState().order[0]);
    expect(plain(document.querySelector('[data-slot="command-status"]')?.textContent)).toBe(
      "Rejected: camera_busyCamera busy with another operationcamera is busy",
    );
    expect(screen.getByRole("button", { name: "Apply" })).toHaveProperty("disabled", false);
  });

  it("shows a record another control started, and blocks the duplicate", () => {
    begin("camera.start_stream", "camera");
    render(<CommandButton action="camera.start_stream" label="Start live view" payload={{ format_index: 0 }} />);
    expect(screen.getByRole("button", { name: "Start live view" })).toHaveProperty("disabled", true);
    expect(screen.getByText(REASONS.duplicate)).not.toBeNull();
    expect(plain(document.querySelector('[data-slot="command-status"]')?.textContent)).toContain("Working…");
  });

  it("never blocks an abort-class action on another in flight", () => {
    begin("mount.abort", "mount");
    render(<CommandButton action="mount.abort" label="Stop mount motion" />);
    expect(screen.getByRole("button", { name: "Stop mount motion" })).toHaveProperty("disabled", false);
  });

  it("does not show an old finished record, only ones since it was shown", () => {
    const old = begin("camera.capture", "camera");
    if (old.ok) reject(old.id);
    vi.advanceTimersByTime(1000);
    render(<CommandButton action="camera.capture" label="Capture" />);
    expect(document.querySelector('[data-slot="command-status"]')).toBeNull();
  });

  it("asks before sending again after an Indeterminate outcome, with no default button", async () => {
    vi.useRealTimers();
    const custom = vi.fn((confirmed: boolean): RunHandle => (confirmed
      ? begin("camera.capture", "camera", true)
      : { ok: false, reason: "confirm-after-indeterminate", blockingId: "cmd-x" }));
    render(<CommandButton action="camera.capture" label="Capture" run={custom} />);

    fireEvent.click(screen.getByRole("button", { name: "Capture" }));
    const dialog = await screen.findByRole("alertdialog");
    expect(dialog.textContent).toContain("Send “Capture” again?");
    expect(dialog.textContent).toContain("Sending it again may repeat it.");
    await waitFor(() => expect(document.activeElement).toBe(dialog));

    fireEvent.click(screen.getByRole("button", { name: "Do not send" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(custom).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Capture" }));
    fireEvent.click(await screen.findByRole("button", { name: "Send again" }));
    expect(custom).toHaveBeenLastCalledWith(true);
    expect(commandStore.getState().order).toHaveLength(1);
  });
});
