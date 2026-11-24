/*
 * Fixtures for the inspector's tests, shaped like the legacy
 * CameraControls characterization fixtures so the ported tests read the same.
 * Test-only: never imported by app code.
 */

import type { CamFormat, CamParam, CameraDescriptor, CaptureResult, DriverCapabilityReport } from "@/api/achernar";
import type { EquipmentState } from "@/types/achernar";

export type LiveCamera = NonNullable<EquipmentState["camera"]>;

export const liveviewFormat: CamFormat = {
  index: 0, format: "JPEG", width: 960, height: 640, bin: 1, framerate: 30, mode: "liveview",
};
export const stillFormat: CamFormat = {
  index: 1, format: "CR3", width: 6000, height: 4000, bin: 1, framerate: 0, mode: "still",
};

export function control(overrides: Partial<CamParam> & Pick<CamParam, "name">): CamParam {
  return {
    kind: "number", read_only: false, min: 0, max: 1000, step: 1, default: 0, current: 0, choices: [],
    ...overrides,
  };
}

export function descriptor(overrides: Partial<CameraDescriptor> = {}): CameraDescriptor {
  return {
    connected: true,
    connection_id: "conn-1",
    name: "Canon EOS R50",
    driver_id: "gphoto2",
    device_index: 0,
    hardware_id: null,
    activity: "idle",
    streaming: false,
    active_format_index: null,
    operation_id: null,
    exposure_progress: null,
    temperature_c: null,
    cooler_on: null,
    last_error: null,
    capabilities: {
      supports_stream: true,
      supports_dedicated_still: true,
      supports_exposure_abort: false,
      supports_cooling: false,
      supports_temperature: false,
      supports_hardware_binning: false,
      supports_roi: false,
    },
    formats: [liveviewFormat, stillFormat],
    controls: [],
    latest_frame: null,
    ...overrides,
  };
}

export function liveCamera(overrides: Partial<LiveCamera> = {}): LiveCamera {
  return {
    connected: true, connection_id: "conn-1", driver_id: "gphoto2", device_index: 0, name: "Canon EOS R50",
    streaming: false, status: "idle", cooling: false, temperature: null,
    ...overrides,
  };
}

export const drivers: DriverCapabilityReport = {
  bridge_version: "test",
  camera: [
    { id: "gphoto2", label: "gPhoto2 (DSLR)", compiled: true, enabled: true },
    { id: "sim", label: "Simulator", compiled: true, enabled: true },
  ],
  mount: [],
  focuser: [],
};

export const SHA = "9f2c4e1ab07d33c58e6f0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f";

export function captureResult(metadata: Partial<CaptureResult["metadata"]> = {}, patch: Partial<CaptureResult> = {}): CaptureResult {
  return {
    capture_id: "cap-1",
    id: "frame-1",
    status: "committed",
    width: 6000,
    height: 4000,
    relative_dir: "2026-11-23/cap-1",
    assets: [
      { role: "native_raw", media_type: "image/x-canon-cr3", relative_path: "2026-11-23/cap-1/IMG_0001.CR3", byte_length: 24_100_000, sha256: SHA },
    ],
    retention: {
      requested_policy: "retain_on_camera",
      effective_policy: "retain_on_camera",
      policy_version: 1,
      camera_copy_state: "retained",
      camera_files_deleted: false,
      deletion_eligible: false,
      reason: "Retained by policy.",
    },
    path: "2026-11-23/cap-1/IMG_0001.CR3",
    metadata: {
      exposure: 1,
      requested_exposure: 1,
      exposure_error_stops: 0,
      gain: 0,
      temperature: 0,
      temperature_state: "missing",
      timestamp: "2026-11-23T22:00:00Z",
      completed_at: "2026-11-23T22:00:01Z",
      ...metadata,
    },
    ...patch,
  };
}

/** A daemon refusal as `httpJson` throws it: `HttpError` with the `{error:{code,message}}` body. */
export function daemonRefusal(status: number, code: string, message: string): Error {
  return Object.assign(new Error(`HTTP ${status}`), { status, bodyText: JSON.stringify({ error: { code, message } }) });
}

/** Display text with the fixed thin spaces (U+202F, U+00A0) written as plain spaces. */
export function plain(text: string | null | undefined): string {
  return (text ?? "").replace(/[\u00A0\u202F]/g, " ");
}
