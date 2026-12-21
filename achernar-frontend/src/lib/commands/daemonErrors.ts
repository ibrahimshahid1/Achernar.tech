/*
 * Daemon error codes and the plain-language line shown under them (plan 4.5,
 * rule 6). The code itself is always shown verbatim; this only adds a line a
 * tired operator can read at a glance.
 *
 * Every code here was read from the daemon source, not guessed:
 * - `api/api_error.rs`, `api/camera.rs` (including `capture_error_code`),
 *   `api/mod.rs` (`connect_error_code`), `api/mount.rs`, `api/focuser.rs`,
 *   `api/filter_wheel.rs`, `api/focus.rs` (`focus_api_error`), `api/coc.rs`,
 *   `api/plate_solve.rs`;
 * - the equipment layer's `{kind}_{class}` codes (`equipment/types.rs`
 *   `ErrorClass::as_str`, `api/equipment.rs` `device_error`, `not_connected`,
 *   `{kind}_connect_failed`), the gate's codes (`equipment/commands.rs`
 *   `GateError::code`, `equipment/coord.rs`) and the driver refusals
 *   (`equipment/spine.rs` `DriverRefusal`).
 *
 * Mount and focuser routes no longer return bare statuses: the equipment layer
 * answers `{error: {code, message}}` with `{kind}_{class}` codes. Bare statuses
 * survive only where axum answers before a handler runs (JSON extractor
 * rejections: 400, 415, 422 with a plain-text body; unknown routes: 404, 405)
 * and in two legacy handlers (`/mount/slew-target` 501, a focus route's 500).
 */

/** The equipment kinds as the daemon spells them (`kind_name`). */
export const DEVICE_KINDS = [
  "camera",
  "mount",
  "focuser",
  "filter_wheel",
  "guider",
  "weather",
  "safety_monitor",
  "rotator",
  "cover_calibrator",
  "switch",
  "dome",
] as const;
export type DeviceKind = (typeof DEVICE_KINDS)[number];

export const DEVICE_NOUN: Readonly<Record<DeviceKind, string>> = {
  camera: "Camera",
  mount: "Mount",
  focuser: "Focuser",
  filter_wheel: "Filter wheel",
  guider: "Guider",
  weather: "Weather station",
  safety_monitor: "Safety monitor",
  rotator: "Rotator",
  cover_calibrator: "Cover calibrator",
  switch: "Switch",
  dome: "Dome",
};

const KIND_SET: ReadonlySet<string> = new Set(DEVICE_KINDS);

export function isDeviceKind(value: unknown): value is DeviceKind {
  return typeof value === "string" && KIND_SET.has(value);
}

/** Spellings the daemon's `kind_from_str` accepts, plus the frontend's hyphenated ones. */
const KIND_ALIASES: Readonly<Record<string, DeviceKind>> = {
  telescope: "mount",
  filterwheel: "filter_wheel",
  covercalibrator: "cover_calibrator",
  cover: "cover_calibrator",
  observingconditions: "weather",
  safetymonitor: "safety_monitor",
  safety: "safety_monitor",
};

/** `"filter-wheel"`, `"FilterWheel"`, `"telescope"` → the daemon's kind name, or null. */
export function normaliseKind(value: unknown): DeviceKind | null {
  if (typeof value !== "string") return null;
  const key = value.trim().toLowerCase().replace(/-/g, "_");
  if (isDeviceKind(key)) return key;
  const alias = key.replace(/_/g, "");
  return Object.hasOwn(KIND_ALIASES, alias) ? KIND_ALIASES[alias] : null;
}

/** The kind an action addresses, from its namespace (`mount.abort` → mount). */
export function kindOfAction(action: string | undefined): DeviceKind | null {
  if (!action) return null;
  const namespace = action.split(".")[0];
  if (namespace === "focus") return "focuser";
  return isDeviceKind(namespace) ? namespace : null;
}

/** `ErrorClass::as_str` plus `connect_failed`, worded for the device. */
const CLASS_TEXT: Readonly<Record<string, (noun: string) => string>> = {
  not_connected: (n) => `${n} not connected`,
  disconnected: (n) => `${n} disconnected`,
  unsupported: (n) => `${n} driver does not support this`,
  invalid_value: (n) => `${n} refused the value`,
  invalid_while_parked: () => "Not allowed while the mount is parked",
  invalid_operation: (n) => `${n} refused the command in its current state`,
  timeout: (n) => `${n} did not answer in time`,
  outcome_unknown: (n) => `${n} may or may not have carried out the command`,
  transport: (n) => `Lost contact with the ${n.toLowerCase()} driver`,
  driver: (n) => `${n} driver reported an error`,
  cancelled: () => "Cancelled before it completed",
  safety_rejected: () => "Refused by a safety check",
  ownership_conflict: (n) => `Another operation is using the ${n.toLowerCase()}`,
  connect_failed: (n) => `${n} connection failed`,
};

/** Codes with a fixed meaning. The first three are the plan's own wording (rule 6). */
const CODE_TEXT: Readonly<Record<string, string>> = {
  capture_duplicate_request: "This capture is already accepted. Checking its result.",
  invalid_client_request_id: "The capture request ID is invalid.",
  camera_busy: "Camera busy with another operation",
  exposure_abort_unsupported: "Only an open bulb exposure can be interrupted",
  camera_reconnect_required: "Stream state uncertain: reconnect the camera",

  // Camera (api/camera.rs, api/api_error.rs, api/mod.rs)
  camera_hardware_error: "The camera driver reported an error",
  camera_has_no_formats: "The camera reports no acquisition formats",
  invalid_camera_format: "This camera does not offer that stream format",
  camera_stream_already_running: "Live view is already running; stop it first",
  still_stream_unarchived: "Still-mode streams cannot be archived; use Capture",
  capture_task_failed: "The capture task stopped unexpectedly",
  capture_attempt_store_failed: "The daemon could not record the capture attempt",
  unknown_camera_control: "The daemon does not know this control",
  unsupported_camera_control: "This camera does not expose this control",
  camera_control_managed: "Live view start and stop manage this control",
  camera_control_read_only: "This control is read-only",
  camera_control_out_of_range: "Value outside the control's range",
  invalid_camera_control_value: "Value not valid for this control",
  camera_control_not_applied: "The camera did not apply the value; check its mode dial and control locks",
  camera_changed_during_read: "The camera changed while it was being read; refresh",
  camera_not_ready: "Camera not ready to capture",
  invalid_capture_settings: "Capture settings not valid for this camera",
  camera_state_conflict: "Camera busy or in the wrong state for a capture",
  capture_timeout: "The capture did not finish in time",
  capture_format_unsupported: "This camera cannot save the requested format",
  capture_archive_unavailable: "The capture archive is unavailable",
  capture_failed: "Capture failed",
  invalid_camera_selection: "That camera selection is not valid",
  camera_not_found: "Camera not found; scan again",
  camera_already_connected: "A camera is already connected; disconnect it first",

  // Connect and discovery (api/mod.rs, equipment/spine.rs)
  missing_driver: "Choose a driver first",
  unsupported_equipment_type: "The daemon does not handle this kind of device",
  invalid_discovery_request: "Discovery request not valid",
  driver_not_available: "This driver is not available in this daemon build",
  driver_retired: "This driver was retired; use its replacement",
  unsupported_driver: "The daemon does not know this driver",

  // The command gate (equipment/commands.rs, equipment/coord.rs)
  ownership_conflict: "Another operation holds this device",
  safety_rejected: "Refused by a safety check",
  resume_block_active: "A resume block refuses automatic commands",
  not_connected: "Device not connected",
  refused: "Refused by policy",
  shutting_down: "The daemon is shutting down",
  guider_stop_failed: "The guider did not stop before the motion",

  // Mount, focuser, filter wheel (api/mount.rs, api/focuser.rs, api/filter_wheel.rs)
  invalid_frame: "Coordinate frame not recognised",
  site_unknown: "No site location is configured",
  mount_site_unknown: "The mount has not reported its site",
  focuser_position_unknown: "Focuser position unknown",
  filter_target_required: "Choose a filter slot or name",

  // Autofocus (api/focus.rs)
  focus_safety_violation: "Refused by an autofocus safety limit",
  focus_measurement_unavailable: "Autofocus could not measure the frames",
  focus_device_not_connected: "A device autofocus needs is not connected",
  focus_busy: "Wait for the current camera operation before starting autofocus",
  focus_unqualified: "Autofocus is not qualified for this camera and focuser",
  focus_timeout: "Autofocus timed out",
  focus_hardware_error: "A device reported an error during autofocus",
  focus_archive_error: "Autofocus could not save its results",
  focus_internal_error: "Autofocus failed inside the daemon",
  focus_task_failed: "The autofocus task stopped unexpectedly",
  invalid_focus_method: "Autofocus method not recognised",
  invalid_sweep_pattern: "Sweep pattern not recognised",

  // COC shadow model and plate solving (api/coc.rs, api/plate_solve.rs)
  coc_configuration: "COC configuration not accepted",
  coc_sample_save: "The COC sample could not be saved",
  coc_review_freeze: "The preview could not be frozen for review",
  invalid_plate_solve_request: "Plate-solve request not valid",
  storage_error: "The daemon's storage reported an error",
  frame_not_found: "Frame not found",
  no_solvable_asset: "This frame has no file a solver can read",
};

/** Every fixed code this module knows, for tests and diagnostics. */
export const KNOWN_FIXED_CODES: readonly string[] = Object.keys(CODE_TEXT);

/** Splits `{kind}_{class}` (`mount_outcome_unknown` → mount, outcome_unknown). */
export function splitKindCode(code: string): { kind: DeviceKind; errorClass: string } | null {
  for (const kind of DEVICE_KINDS) {
    if (code.startsWith(`${kind}_`)) {
      const errorClass = code.slice(kind.length + 1);
      if (Object.hasOwn(CLASS_TEXT, errorClass)) return { kind, errorClass };
    }
  }
  return null;
}

/** The plain-language line for a daemon error code, or null for a code this build does not know. */
export function plainLanguageFor(code: string | null | undefined): string | null {
  if (!code) return null;
  // `hasOwn`, so a code such as "constructor" never reaches Object.prototype.
  if (Object.hasOwn(CODE_TEXT, code)) return CODE_TEXT[code];
  const split = splitKindCode(code);
  return split ? CLASS_TEXT[split.errorClass](DEVICE_NOUN[split.kind]) : null;
}

/**
 * The daemon could not tell whether the command took effect (`{kind}_outcome_unknown`,
 * C-6/O11: an initiator that timed out or lost its transport on a moving operation).
 * These are Indeterminate, not Rejected: the hardware may be moving.
 */
export function isOutcomeUnknownCode(code: string | null | undefined): boolean {
  return code === "capture_duplicate_request" || (typeof code === "string" && code.endsWith("_outcome_unknown"));
}

/**
 * Messages for bare statuses, which carry no code. 412 and 500 are the plan's
 * own words ("Mount not connected", "Driver reported an error").
 */
export function bareStatusText(status: number, kind: DeviceKind | null): string | null {
  const noun = kind ? DEVICE_NOUN[kind] : "Device";
  switch (status) {
    case 400:
    case 415:
    case 422:
      return "The daemon could not read the request";
    case 404:
    case 405:
      return "This daemon has no route for the command";
    case 409:
      return "Refused: conflicts with the device's current state";
    case 412:
      return `${noun} not connected`;
    case 413:
      return "Request too large for the daemon";
    case 423:
      return "Refused while a resume block is active";
    case 500:
    case 502:
      return "Driver reported an error";
    case 501:
      return "Not implemented by this daemon";
    case 503:
      return "The daemon is unavailable";
    case 504:
      return `${noun} did not answer in time`;
    default:
      return null;
  }
}
