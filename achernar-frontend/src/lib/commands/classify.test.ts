import { describe, expect, it } from "vitest";
import { HttpError } from "../../api/http";
import {
  classify,
  outcomeFromResult,
  outcomeFromThrown,
  RELAY_MESSAGES,
  type Classification,
  type CommandOutcome,
} from "./classify";
import { bareStatusText, KNOWN_FIXED_CODES, normaliseKind, plainLanguageFor } from "./daemonErrors";

const direct = (status: number, body: unknown): CommandOutcome => ({ kind: "response", transport: "direct", status, body });
const relay = (status: number, body: unknown): CommandOutcome => ({ kind: "response", transport: "relay", status, body });

/** A tunnel COMMAND_RESULT as Django stores it (`setdefault('daemon_id', …)`). */
const tunnel = (ok: boolean, rest: Record<string, unknown>) => ({ type: "COMMAND_RESULT", command_id: "c-1", daemon_id: "d-1", ok, ...rest });
/** `_local_command_fallback`'s HTTPError body: urllib's reason phrase only. */
const fallback = (phrase: string) => ({ type: "COMMAND_RESULT", ok: false, error: phrase });

type Expected =
  | { state: "accepted"; payload?: Record<string, unknown> | null }
  | { state: "rejected"; code?: string | null; message?: string; plain?: string | null }
  | { state: "not-sent"; reason: string; message?: string }
  | { state: "indeterminate"; reason: string; message?: string };

function check(actual: Classification, expected: Expected) {
  expect(actual.state).toBe(expected.state);
  if (actual.state === "accepted" && expected.state === "accepted" && "payload" in expected) {
    expect(actual.payload).toEqual(expected.payload);
  }
  if (actual.state === "rejected" && expected.state === "rejected") {
    if (expected.code !== undefined) expect(actual.error.code).toBe(expected.code);
    if (expected.message !== undefined) expect(actual.error.message).toBe(expected.message);
    if (expected.plain !== undefined) expect(actual.error.plain).toBe(expected.plain);
  }
  if ((actual.state === "not-sent" || actual.state === "indeterminate") && actual.state === expected.state) {
    expect(actual.reason).toBe(expected.reason);
    if (expected.message !== undefined) expect(actual.error.message).toBe(expected.message);
  }
}

describe("classify: the plan 4.5 response table, one row each", () => {
  it.each<[string, CommandOutcome, Expected, string?]>([
    // Row 1: Direct 2xx; relay 200 ok:true → Accepted
    ["direct 200", direct(200, { status: "streaming", format: "MJPEG" }), { state: "accepted", payload: { status: "streaming", format: "MJPEG" } }],
    ["direct 2xx with an empty body", direct(204, null), { state: "accepted", payload: null }],
    ["duplicate via fallback", relay(409, { ...fallback("Accepted"), error_code: "capture_duplicate_request" }), { state: "indeterminate", reason: "outcome-unknown" }],
    ["duplicate via tunnel", relay(502, tunnel(false, { error: "capture_duplicate_request: Accepted" })), { state: "indeterminate", reason: "outcome-unknown" }],
    ["invalid capture id", direct(400, { error: { code: "invalid_client_request_id", message: "Invalid id" } }), { state: "rejected", code: "invalid_client_request_id" }],
    ["relay 200 ok:true", relay(200, tunnel(true, { payload: { status: "ok", value: 800 } })), { state: "accepted", payload: { status: "ok", value: 800 } }],
    ["relay fallback 200 ok:true", relay(200, { type: "COMMAND_RESULT", ok: true, pending: false, payload: { status: "connected" } }), { state: "accepted", payload: { status: "connected" } }],

    // Row 2: Direct 4xx/5xx with {error:{code,message}} → Rejected, code verbatim
    [
      "direct 409 camera_busy",
      direct(409, { error: { code: "camera_busy", message: "Camera control is busy with another operation" } }),
      { state: "rejected", code: "camera_busy", message: "Camera control is busy with another operation", plain: "Camera busy with another operation" },
    ],
    [
      "direct 412 mount_not_connected (the equipment layer's structured 412)",
      direct(412, { error: { code: "mount_not_connected", message: "No mount is connected" } }),
      { state: "rejected", code: "mount_not_connected", plain: "Mount not connected" },
    ],
    // Row 2, bare statuses: the client-side map
    ["direct bare 412 on a mount action", direct(412, ""), { state: "rejected", code: null, message: "HTTP 412", plain: "Mount not connected" }, "mount.slew"],
    ["direct bare 500", direct(500, null), { state: "rejected", code: null, message: "HTTP 500", plain: "Driver reported an error" }, "focus.run"],
    [
      "direct bare 422 from axum's JSON extractor (plain-text body kept)",
      direct(422, "Failed to deserialize the JSON body into the target type: missing field `ra`"),
      { state: "rejected", code: null, message: "Failed to deserialize the JSON body into the target type: missing field `ra`", plain: "The daemon could not read the request" },
    ],

    // Row 3: Relay 502 ok:false (tunnel) → Rejected, relay string verbatim
    [
      "relay 502 tunnel, camera message only",
      relay(502, tunnel(false, { error: "Camera control is busy with another operation" })),
      { state: "rejected", code: null, message: "Camera control is busy with another operation", plain: null },
    ],
    [
      "relay 502 tunnel, equipment-layer `code: message`",
      relay(502, tunnel(false, { error: "focuser_invalid_value: position 90000 is outside 0..=60000" })),
      { state: "rejected", code: "focuser_invalid_value", message: "focuser_invalid_value: position 90000 is outside 0..=60000", plain: "Focuser refused the value" },
    ],

    // Row 4: Relay fallback 4xx/5xx with only a reason phrase → Rejected, plan wording
    [
      "relay fallback 409 Conflict",
      relay(409, fallback("Conflict")),
      { state: "rejected", code: null, message: "HTTP 409 Conflict (the relay did not forward the daemon's reason)" },
    ],
    [
      "relay fallback 412 Precondition Failed",
      relay(412, fallback("Precondition Failed")),
      { state: "rejected", code: null, message: "HTTP 412 Precondition Failed (the relay did not forward the daemon's reason)" },
    ],

    // Row 5: Relay 503 / 400 "not sent" messages
    ["relay 503 no connected daemon", relay(503, { type: "COMMAND_RESULT", ok: false, error: RELAY_MESSAGES.noConnectedDaemon }), { state: "not-sent", reason: "no-daemon", message: "No connected daemon is available for relay commands." }],
    ["relay 503 no daemon reachable", relay(503, { type: "COMMAND_RESULT", ok: false, error: RELAY_MESSAGES.noDaemonReachable }), { state: "not-sent", reason: "no-daemon", message: "No daemon is reachable, by relay or on localhost." }],
    ["relay 503 no Channels layer", relay(503, { type: "COMMAND_RESULT", ok: false, error: RELAY_MESSAGES.channelsNotConfigured }), { state: "not-sent", reason: "relay-unconfigured", message: "Django Channels layer is not configured." }],
    [
      "relay 400 unsupported action",
      relay(400, { type: "COMMAND_RESULT", ok: false, error: "Unsupported action: camera.levitate", supported_actions: ["camera.capture"] }),
      { state: "not-sent", reason: "unsupported-action", message: "Unsupported action: camera.levitate" },
    ],

    // Row 6: Relay 503 "Local daemon is not reachable from Django." → Indeterminate
    [
      "relay 503 local daemon unreachable (refused or timed out)",
      relay(503, { type: "COMMAND_RESULT", ok: false, error: RELAY_MESSAGES.localDaemonUnreachable }),
      { state: "indeterminate", reason: "relay-lost-reply", message: "Local daemon is not reachable from Django." },
    ],

    // Row 7: Relay 202 pending:true → Indeterminate
    [
      "relay 202 pending",
      relay(202, { type: "COMMAND_RESULT", command_id: "c-9", daemon_id: "d-1", ok: null, pending: true }),
      { state: "indeterminate", reason: "relay-pending" },
    ],

    // Row 8: Network error or browser timeout after the request left → Indeterminate
    ["network error after send", { kind: "network-error", transport: "relay", sent: true, message: "Failed to fetch" }, { state: "indeterminate", reason: "network", message: "Failed to fetch" }],
    ["browser timeout after send", { kind: "timeout", transport: "direct", sent: true, afterMs: 15_000 }, { state: "indeterminate", reason: "timeout" }],
  ])("%s", (_name, outcome, expected, action) => {
    check(classify(outcome, { action }), expected);
  });
});

describe("classify: cases the table leaves to the code", () => {
  it.each<[string, CommandOutcome, Expected, string?]>([
    // The daemon says it cannot tell; Rejected would claim nothing happened.
    [
      "direct 504 mount_outcome_unknown is Indeterminate",
      direct(504, { error: { code: "mount_outcome_unknown", message: "move command outcome unknown: no reply" } }),
      { state: "indeterminate", reason: "outcome-unknown", message: "move command outcome unknown: no reply" },
    ],
    [
      "relay 502 tunnel `focuser_outcome_unknown:` is Indeterminate",
      relay(502, tunnel(false, { error: "focuser_outcome_unknown: move command outcome unknown: no reply" })),
      { state: "indeterminate", reason: "outcome-unknown" },
    ],
    // A fallback 504 hides whether the daemon said *_timeout or *_outcome_unknown.
    [
      "relay fallback 504 Gateway Timeout is Indeterminate",
      relay(504, fallback("Gateway Timeout")),
      { state: "indeterminate", reason: "outcome-unknown", message: "HTTP 504 Gateway Timeout (the relay did not forward the daemon's reason)" },
    ],
    // The tunnel can carry a 502 whose string happens to be a phrase; the ids tell it apart from the fallback.
    [
      "relay 502 fallback Bad Gateway (no command or daemon id)",
      relay(502, fallback("Bad Gateway")),
      { state: "rejected", message: "HTTP 502 Bad Gateway (the relay did not forward the daemon's reason)" },
    ],
    // The daemon's dispatcher refusals: nothing ran.
    [
      "relay 502 tunnel, direct-only command (D12)",
      relay(502, tunnel(false, { error: "mount.move_axis is not available over the relay; use the direct daemon API" })),
      { state: "not-sent", reason: "relay-disallowed" },
    ],
    [
      "relay 502 tunnel, unsupported relay action",
      relay(502, tunnel(false, { error: "Unsupported relay action: mount.levitate. See GET /api/v1/commands for the 52 this daemon handles." })),
      { state: "not-sent", reason: "unsupported-action" },
    ],
    ["relay 400 action is required.", relay(400, { status: "error", detail: "action is required." }), { state: "not-sent", reason: "validation" }],
    // Not a Django body at all: a proxy page.
    ["relay 504 HTML from a proxy", relay(504, "<html>Gateway Time-out</html>"), { state: "indeterminate", reason: "unreadable-reply" }],
    ["relay 403 HTML from a proxy", relay(403, "<html>Forbidden</html>"), { state: "not-sent", reason: "validation" }],
    ["direct bare 502 from a proxy", direct(502, "<html>Bad Gateway</html>"), { state: "indeterminate", reason: "unreadable-reply" }],
    ["relay 2xx without a command result", relay(200, { hello: "world" }), { state: "indeterminate", reason: "unreadable-reply" }],
    ["network error before send", { kind: "network-error", transport: "direct", sent: false }, { state: "not-sent", reason: "unreachable" }],
    ["timeout before send", { kind: "timeout", transport: "direct", sent: false }, { state: "not-sent", reason: "unreachable" }],
    ["unreadable 2xx", { kind: "unreadable-response", transport: "direct", message: "Unexpected token <" }, { state: "indeterminate", reason: "unreadable-reply" }],
    ["client refused before sending", { kind: "not-sent", reason: "validation", message: "mount.sync requires a numeric \"ra\" (got undefined)." }, { state: "not-sent", reason: "validation" }],
  ])("%s", (_name, outcome, expected, action) => {
    check(classify(outcome, { action }), expected);
  });

  it("never classifies by ok:false alone", () => {
    const bodies = [
      relay(503, { ok: false, error: RELAY_MESSAGES.noDaemonReachable }),
      relay(503, { ok: false, error: RELAY_MESSAGES.localDaemonUnreachable }),
      relay(409, fallback("Conflict")),
      relay(502, tunnel(false, { error: "mount_outcome_unknown: x" })),
    ];
    expect(bodies.map((b) => classify(b).state)).toEqual(["not-sent", "indeterminate", "rejected", "indeterminate"]);
  });

  it("matches the relay strings exactly, not loosely", () => {
    // A trailing-dot difference is a different message, so it falls to the generic path.
    const near = classify(relay(503, { ok: false, error: "No daemon is reachable, by relay or on localhost" }));
    expect(near.state).not.toBe("not-sent");
  });

  it("names the device in bare 412s from the action or an explicit kind", () => {
    const focuser = classify(direct(412, ""), { action: "focuser.move_absolute" });
    expect(focuser.state === "rejected" && focuser.error.plain).toBe("Focuser not connected");
    const camera = classify(direct(412, ""), { action: "equipment.connect", kind: "camera" });
    expect(camera.state === "rejected" && camera.error.plain).toBe("Camera not connected");
    const unknown = classify(direct(412, ""));
    expect(unknown.state === "rejected" && unknown.error.plain).toBe("Device not connected");
  });
});

describe("builders from what api/achernar.ts hands a caller", () => {
  it("restores the relay status from a returned result", () => {
    expect(outcomeFromResult({ ok: true, payload: { a: 1 } }, "relay")).toEqual({ kind: "response", transport: "relay", status: 200, body: { ok: true, payload: { a: 1 } } });
    expect(outcomeFromResult({ ok: null, pending: true }, "relay")).toMatchObject({ status: 202 });
    expect(outcomeFromResult({ ok: true, payload: { a: 1 } }, "direct")).toEqual({ kind: "response", transport: "direct", status: 200, body: { a: 1 } });
  });

  it("reads HttpError status and body text", () => {
    const thrown = new HttpError("Camera control is busy with another operation", 409, JSON.stringify({ error: { code: "camera_busy", message: "Camera control is busy with another operation" } }));
    const outcome = outcomeFromThrown(thrown, { transport: "direct" });
    expect(outcome).toEqual({ kind: "response", transport: "direct", status: 409, body: { error: { code: "camera_busy", message: "Camera control is busy with another operation" } } });
    expect(classify(outcome).state).toBe("rejected");
  });

  it("keeps a non-JSON HttpError body as text and a missing one as null", () => {
    expect(outcomeFromThrown(new HttpError("x", 422, "missing field `ra`"), { transport: "direct" })).toMatchObject({ body: "missing field `ra`" });
    expect(outcomeFromThrown(new HttpError("x", 500), { transport: "direct" })).toMatchObject({ body: null });
  });

  it.each<[string, unknown, string, string?]>([
    ["TypeError from fetch", new TypeError("Failed to fetch"), "indeterminate", "network"],
    ["TimeoutError DOMException", new DOMException("signal timed out", "TimeoutError"), "indeterminate", "timeout"],
    ["AbortError DOMException", new DOMException("aborted", "AbortError"), "indeterminate", "timeout"],
    ["SyntaxError from JSON.parse", new SyntaxError("Unexpected token <"), "indeterminate", "unreadable-reply"],
    ["sendFor's pending throw", new Error("equipment.connect is still running on the daemon."), "indeterminate", "relay-pending"],
    ["send()'s unpublished action", new Error("The daemon does not publish \"camera.levitate\". See GET /api/v1/commands for what this build handles."), "not-sent", "unsupported-action"],
    ["requireNumber validation", new Error("focuser.move_absolute requires a numeric \"position\" (got undefined)."), "not-sent", "validation"],
    ["mountTarget validation", new Error("mount.slew requires ra in hours, 0 <= ra < 24 (got 25)."), "not-sent", "validation"],
    ["an unknown error, assumed sent", new Error("something odd"), "indeterminate", "network"],
  ])("%s", (_name, thrown, state, reason) => {
    const result = classify(outcomeFromThrown(thrown, { transport: "relay" }));
    expect(result.state).toBe(state);
    if (reason && (result.state === "indeterminate" || result.state === "not-sent")) expect(result.reason).toBe(reason);
  });

  it("treats a network error as not sent only when the caller proves it", () => {
    expect(classify(outcomeFromThrown(new TypeError("Failed to fetch"), { transport: "direct", sent: false })).state).toBe("not-sent");
  });
});

describe("daemon error text (rule 6)", () => {
  it.each([
    ["camera_busy", "Camera busy with another operation"],
    ["exposure_abort_unsupported", "Only an open bulb exposure can be interrupted"],
    ["camera_reconnect_required", "Stream state uncertain: reconnect the camera"],
    ["camera_not_connected", "Camera not connected"],
    ["mount_not_connected", "Mount not connected"],
    ["filter_wheel_connect_failed", "Filter wheel connection failed"],
    ["mount_invalid_while_parked", "Not allowed while the mount is parked"],
    ["guider_ownership_conflict", "Another operation is using the guider"],
    ["focus_unqualified", "Autofocus is not qualified for this camera and focuser"],
    ["resume_block_active", "A resume block refuses automatic commands"],
  ])("%s → %s", (code, text) => {
    expect(plainLanguageFor(code)).toBe(text);
  });

  it("knows nothing about codes it was not given, including prototype names", () => {
    expect(plainLanguageFor("made_up_code")).toBeNull();
    expect(plainLanguageFor("constructor")).toBeNull();
    expect(plainLanguageFor("camera_toString")).toBeNull();
    expect(plainLanguageFor(null)).toBeNull();
  });

  it("has a non-empty line for every fixed code", () => {
    for (const code of KNOWN_FIXED_CODES) expect(plainLanguageFor(code)).toMatch(/\S/);
  });

  it("maps the plan's bare statuses", () => {
    expect(bareStatusText(412, "mount")).toBe("Mount not connected");
    expect(bareStatusText(500, "focuser")).toBe("Driver reported an error");
    expect(bareStatusText(418, null)).toBeNull();
  });

  it("normalises equipment kinds the way the daemon reads them", () => {
    expect(normaliseKind("filter-wheel")).toBe("filter_wheel");
    expect(normaliseKind("FilterWheel")).toBe("filter_wheel");
    expect(normaliseKind("telescope")).toBe("mount");
    expect(normaliseKind("Camera ")).toBe("camera");
    expect(normaliseKind("toaster")).toBeNull();
    expect(normaliseKind(3)).toBeNull();
  });
});
