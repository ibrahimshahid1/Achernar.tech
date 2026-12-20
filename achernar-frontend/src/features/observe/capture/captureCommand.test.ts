import { QueryClient } from "@tanstack/react-query";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { describe, expect, it, vi } from "vitest";
import type { CameraDescriptor, CamFormat } from "../../../api/achernar";
import { createRecord, reduce } from "../../../lib/commands/lifecycle";
import { NotSentError } from "../../../lib/commands/runner";
import { runCapture, bundleSend, captureGain, capturePayload, committedCapture, type CaptureTransport } from "./captureCommand";

const sensor: CamFormat = { index: 7, format: "Mono16", width: 1280, height: 960, bin: 2, framerate: -1, mode: "liveview" };

function camera(dedicated: boolean, streaming = false): CameraDescriptor {
  return {
    connected: true,
    connection_id: "c1",
    streaming,
    capabilities: { supports_stream: true, supports_dedicated_still: dedicated },
    formats: [sensor],
    controls: [],
  } as unknown as CameraDescriptor;
}

function transport(reply = { ok: true as const, payload: { status: "committed" } }): CaptureTransport & { command: ReturnType<typeof vi.fn>; startCameraStream: ReturnType<typeof vi.fn> } {
  return { command: vi.fn().mockResolvedValue(reply), startCameraStream: vi.fn().mockResolvedValue({}) };
}

describe("correlated capture", () => {
  it.each(["committed", "failed", "unknown"])("recovers %s without triggering twice", async (status) => {
    vi.useFakeTimers();
    try {
      const t = transport();
      t.command.mockRejectedValueOnce(new TypeError("lost reply")).mockImplementation(async (_, payload) => ({
        ok: true, payload: {
          ...payload, status, capture_id: "attempt", frame_id: "frame", error: "Camera failed",
          result: { ...payload, status, id: "frame", capture_id: "attempt" },
        },
      }));
      const handle = runCapture({ client: new QueryClient(), descriptor: camera(true), format: undefined,
        exposure: 1, gain: undefined, confirmed: true, recoverable: true, transport: t });
      if (!handle.ok) throw Error(handle.reason);
      await vi.advanceTimersByTimeAsync(status === "unknown" ? 301000 : 2000);
      const record = await handle.done;
      const id = t.command.mock.calls[0][1].client_request_id;
      expect(id).toMatch(/^[a-zA-Z0-9_-]{1,64}$/);
      expect(t.command.mock.calls.slice(1).length).toBeGreaterThan(0);
      for (const call of t.command.mock.calls.slice(1)) expect(call).toEqual(["camera.capture_result", { client_request_id: id }]);
      expect(record.watchUntil).toBeNull();
      if (status === "committed") {
        expect(record.state).toBe("verified-late");
        expect(useSessionCaptures.getState().captures[0].result.client_request_id).toBe(id);
      } else if (status === "failed") {
        expect(record.error?.message).toBe("Camera failed");
        expect(record.state).toBe("rejected");
      } else expect(record.state).toBe("indeterminate");
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("bundleSend", () => {
  it("hands the runner the transport's own reply, not the unwrapped payload", async () => {
    const pending = { ok: null, pending: true };
    const t = transport(pending as never);
    await expect(bundleSend(camera(true), undefined, { exposure: 30 }, () => {}, t)()).resolves.toBe(pending);
    expect(t.command).toHaveBeenCalledWith("camera.capture", { exposure: 30, binning: 1, retention_policy: "retain_on_camera" });
    expect(t.startCameraStream).not.toHaveBeenCalled();
  });

  it("starts the stream first on a camera without dedicated stills", async () => {
    const t = transport();
    const started = vi.fn();
    await bundleSend(camera(false), sensor, { exposure: 2, gain: 120 }, started, t)();
    expect(t.startCameraStream).toHaveBeenCalledWith(7);
    expect(started).toHaveBeenCalledTimes(1);
    expect(t.command).toHaveBeenCalledWith("camera.capture", { exposure: 2, gain: 120, binning: 2, retention_policy: "retain_on_camera" });
  });

  it.each([
    ["no camera", null, sensor, "No camera connected."],
    ["no stream format", camera(false), undefined, "Select an available sensor stream format before capturing."],
  ])("turns captureCameraBundle's refusal before any request into Not sent: %s", async (_case, descriptor, format, message) => {
    const t = transport();
    const send = bundleSend(descriptor, format, { exposure: 1 }, () => {}, t);
    await expect(send()).rejects.toEqual(new NotSentError(message));
    await expect(send()).rejects.toBeInstanceOf(NotSentError);
    expect(t.command).not.toHaveBeenCalled();
  });

  it("lets a failure after a request left propagate as it is", async () => {
    const t = transport();
    const refusal = Object.assign(new Error("HTTP 409"), { status: 409 });
    t.startCameraStream.mockRejectedValue(refusal);
    await expect(bundleSend(camera(false), sensor, { exposure: 1 }, () => {}, t)()).rejects.toBe(refusal);
  });
});

describe("captureGain", () => {
  it("sends a numeric gain control's rounded value only", () => {
    const base = { read_only: false, min: 0, max: 500, step: 1, default: 0, choices: [] };
    expect(captureGain([{ ...base, name: "gain", kind: "number", current: 120.6 }])).toBe(121);
    expect(captureGain([{ ...base, name: "gain", kind: "selection", choices: ["Low", "High"], current: 1 }])).toBeUndefined();
    expect(captureGain([{ ...base, name: "iso", kind: "selection", choices: ["100"], current: 0 }])).toBeUndefined();
    expect(captureGain(null)).toBeUndefined();
  });

  it("keeps gain out of the payload when there is none", () => {
    expect(capturePayload(1, undefined)).toEqual({ exposure: 1 });
    expect(capturePayload(1, 0)).toEqual({ exposure: 1, gain: 0 });
  });
});

describe("committedCapture", () => {
  it("returns the bundle only when the daemon committed one", () => {
    const at = 0;
    const base = reduce(createRecord({ id: "c", action: "camera.capture", target: "camera", at }), { type: "request", at });
    const accepted = (payload: Record<string, unknown>) => reduce(base, { type: "outcome", at, classification: { state: "accepted", payload } });
    expect(committedCapture(accepted({ status: "committed", id: "frame-1" }))?.id).toBe("frame-1");
    expect(committedCapture(accepted({ status: "failed", id: "frame-1" }))).toBeNull();
    expect(committedCapture(base)).toBeNull();
  });
});
