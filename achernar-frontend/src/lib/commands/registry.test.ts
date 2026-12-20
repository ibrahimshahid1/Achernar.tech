import { describe, expect, it } from "vitest";
import type { EquipmentState } from "../../types/achernar";
import { createCommandStore } from "./lifecycle";
import {
  ActionRegistry,
  actionRegistry,
  commandInput,
  HARDWARE_ACTIONS,
  relayAllowedFor,
  riskFor,
  type HardwareActionDef,
} from "./registry";
import { isVerifierId } from "./verify";

/**
 * The daemon's POST commands as `achernar-daemon/src/relay_commands.rs`
 * published them when this registry was written, with `relay_allowed`. At
 * run time `GET /api/v1/commands` is the authority; this snapshot only
 * proves the static defaults were checked against it.
 */
const DAEMON_POST_COMMANDS: ReadonlyArray<[string, boolean]> = [
  ["equipment.discover", true], ["equipment.connect", true], ["equipment.disconnect", true],
  ["coc.configure", true], ["coc.freeze_sample", true], ["coc.save_sample", true],
  ["camera.set_parameter", true], ["camera.start_stream", true], ["camera.stop_stream", true],
  ["camera.abort", true], ["camera.abort_exposure", true], ["camera.capture", true], ["camera.snapshot", true],
  ["mount.slew", true], ["mount.sync", true], ["mount.set_tracking", true], ["mount.abort", true],
  ["mount.park", true], ["mount.unpark", true], ["mount.find_home", true], ["mount.center", true],
  ["mount.move_axis", false], ["mount.pulse_guide", false], ["mount.set_tracking_rate", true],
  ["mount.set_guide_rates", true], ["mount.site_sync", true],
  ["focuser.move_relative", true], ["focuser.move_absolute", true], ["focuser.abort", true],
  ["focuser.set_tempcomp", true], ["focuser.sync", true], ["focuser.set_position", true],
  ["filter_wheel.change", true], ["filter_wheel.abort", true], ["filter_wheel.import_seed", true],
  ["guider.start", true], ["guider.stop", true], ["guider.pause", true], ["guider.resume", true], ["guider.dither", true],
  ["equipment.estop", true], ["equipment.clear_resume_block", true],
];
/** POST, but a read with no hardware effect: no lifecycle. */
const NOT_COMMANDS = new Set(["camera.snapshot"]);

const hw = (id: string): HardwareActionDef => {
  const def = actionRegistry.hardware(id);
  if (!def) throw new Error(`missing ${id}`);
  return def;
};

describe("hardware actions against the daemon's registry", () => {
  it("covers every published POST command that moves or changes hardware", () => {
    for (const [name] of DAEMON_POST_COMMANDS) {
      if (NOT_COMMANDS.has(name)) continue;
      expect(actionRegistry.hardware(name), name).toBeDefined();
    }
  });

  it("names no daemon command the daemon does not publish", () => {
    const published = new Set(DAEMON_POST_COMMANDS.map(([name]) => name));
    const commands = HARDWARE_ACTIONS.filter((d) => d.transport === "command").map((d) => d.id);
    expect(commands.filter((id) => !published.has(id))).toEqual([]);
  });

  it("matches the daemon's relay_allowed for every command", () => {
    for (const [name, allowed] of DAEMON_POST_COMMANDS) {
      if (NOT_COMMANDS.has(name)) continue;
      expect(hw(name).relayAllowed, name).toBe(allowed);
    }
  });

  it("never relays autofocus (direct HTTP only, by design)", () => {
    expect(relayAllowedFor(hw("focus.run"), { relay_allowed: true })).toBe(false);
    expect(hw("focus.abort")).toMatchObject({ transport: "direct-http", path: "focus/abort" });
  });

  it("prefers the daemon's published flag over the static default", () => {
    expect(relayAllowedFor(hw("mount.slew"), { relay_allowed: false })).toBe(false);
    expect(relayAllowedFor(hw("mount.move_axis"), { relay_allowed: true })).toBe(true);
    expect(relayAllowedFor(hw("mount.move_axis"), {})).toBe(false);
    expect(relayAllowedFor(hw("mount.slew"), null)).toBe(true);
  });

  it("points every action at a verifier that exists", () => {
    for (const def of HARDWARE_ACTIONS) expect(isVerifierId(def.verifier), def.id).toBe(true);
  });
});

describe("abort class, late verification and risk (plan 4.5 rules 3, 4, 8)", () => {
  it("marks the plan's abort-class actions, plus the daemon's D19 abort paths", () => {
    const abortClass = actionRegistry.list({ abortClass: true }).map((d) => d.id).sort();
    expect(abortClass).toEqual([
      // Plan 4.5 rule 3
      "camera.abort_exposure", "focus.abort", "focuser.abort", "motion.stop", "mount.abort",
      // D19: each reports its own outcome and is never refused
      "equipment.estop", "filter_wheel.abort", "guider.stop",
    ].sort());
  });

  it("watches late exactly the commands with an observable effect (rule 4)", () => {
    const late = HARDWARE_ACTIONS.filter((d) => d.lateVerifiable).map((d) => d.id).sort();
    expect(late).toEqual(["camera.abort", "camera.start_stream", "camera.stop_stream", "equipment.connect", "equipment.disconnect", "mount.set_tracking"]);
  });

  it.each([
    ["focuser.move_relative", "low"], // focuser nudge
    ["camera.set_parameter", "low"], // control change
    ["camera.start_stream", "low"],
    ["camera.stop_stream", "low"],
    ["mount.slew", "medium"],
    ["focus.run", "medium"], // autofocus start
    ["mount.sync", "high"],
  ])("%s is %s risk", (id, risk) => {
    expect(hw(id).risk).toBe(risk);
  });

  it("never asks for confirmation on an abort-class action", () => {
    for (const def of HARDWARE_ACTIONS.filter((d) => d.abortClass)) expect(def.risk, def.id).toBe("low");
  });

  it("raises a camera disconnect during an exposure to high", () => {
    const exposing = { connected: true, camera: { cooling: false, temperature: null, status: "exposing" } } as EquipmentState;
    const idle = { connected: true, camera: { cooling: false, temperature: null, status: "idle" } } as EquipmentState;
    const disconnect = hw("equipment.disconnect");
    expect(riskFor(disconnect, { equipment_type: "camera" }, exposing)).toBe("high");
    expect(riskFor(disconnect, { equipment_type: "camera" }, idle)).toBe("low");
    expect(riskFor(disconnect, { equipment_type: "mount" }, exposing)).toBe("low");
    expect(riskFor(disconnect, { equipment_type: "camera" }, null)).toBe("low");
  });

  it("Stop motion fans out to the three motion aborts with the plan's label", () => {
    expect(hw("motion.stop")).toMatchObject({
      label: "Stop motion (mount, focuser, autofocus)",
      transport: "composite",
      fansOut: ["mount.abort", "focuser.abort", "focus.abort"],
    });
    for (const id of hw("motion.stop").fansOut ?? []) expect(hw(id).abortClass).toBe(true);
  });

  it("never labels a control that cannot abort an exposure with a bare Abort (plan 4.4)", () => {
    expect(HARDWARE_ACTIONS.filter((def) => /^Abort\b/.test(def.label)).map((def) => def.id)).toEqual(["camera.abort_exposure"]);
  });
});

describe("targets and the lifecycle store", () => {
  it.each<[string, Record<string, unknown>, string]>([
    ["equipment.connect", { equipment_type: "filter-wheel" }, "filter_wheel"],
    ["equipment.disconnect", {}, "device"],
    ["camera.set_parameter", { name: "iso", value: 4 }, "camera:iso"],
    ["camera.start_stream", { format_index: 0 }, "camera"],
    ["mount.move_axis", { axis: 1, rate_deg_s: 0.5 }, "mount:axis1"],
    ["equipment.clear_resume_block", { id: "b7" }, "resume_block:b7"],
    ["equipment.discover", {}, "discover:all"],
  ])("%s %j → %s", (id, payload, target) => {
    expect(hw(id).target(payload)).toBe(target);
  });

  it("builds the store's begin input, so duplicates block per action and target", () => {
    const store = createCommandStore({ now: () => 0 });
    const iso = commandInput(hw("camera.set_parameter"), { name: "iso", value: 4 }, "ISO 800");
    expect(iso).toEqual({ action: "camera.set_parameter", target: "camera:iso", payload: { name: "iso", value: 4 }, subject: "ISO 800", abortClass: false, lateVerifiable: false });
    expect(store.getState().begin(iso).ok).toBe(true);
    expect(store.getState().begin(iso).ok).toBe(false);
    const abort = commandInput(hw("mount.abort"));
    expect(store.getState().begin(abort).ok).toBe(true);
    expect(store.getState().begin(abort).ok).toBe(true);
  });
});

describe("ActionRegistry", () => {
  it("looks actions up and lists them in registration order", () => {
    expect(actionRegistry.has("camera.capture")).toBe(true);
    expect(actionRegistry.get("camera.capture")?.label).toBe("Capture frame");
    expect(actionRegistry.get("nope")).toBeUndefined();
    expect(actionRegistry.list({ group: "Focuser" }).map((d) => d.id)).toEqual([
      "focuser.move_relative", "focuser.move_absolute", "focuser.set_tempcomp", "focuser.sync",
      "focuser.set_position", "focuser.abort", "focus.run", "focus.abort",
    ]);
    expect(actionRegistry.list({ kind: "navigation" })).toEqual([]);
  });

  it("has unique ids and refuses a duplicate registration", () => {
    const ids = HARDWARE_ACTIONS.map((d) => d.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(() => new ActionRegistry(HARDWARE_ACTIONS).register(HARDWARE_ACTIONS[0])).toThrow(/already registered/);
  });

  it("returns undefined from hardware() for a non-hardware action", () => {
    const registry = new ActionRegistry([{ id: "nav.observe", label: "Go to Observe", group: "Navigate", kind: "navigation", risk: "none" }]);
    expect(registry.hardware("nav.observe")).toBeUndefined();
    expect(registry.get("nav.observe")?.kind).toBe("navigation");
  });

  it("searches labels first, then ids and aliases", () => {
    expect(actionRegistry.search("start live").map((d) => d.id)).toEqual(["camera.start_stream"]);
    expect(actionRegistry.search("liveview").map((d) => d.id)).toEqual(["camera.start_stream"]);
    expect(actionRegistry.search("autofocus")[0].id).toBe("focus.run");
    expect(actionRegistry.search("stop")[0].label.toLowerCase().startsWith("stop")).toBe(true);
    expect(actionRegistry.search("").length).toBe(HARDWARE_ACTIONS.length);
  });
});
