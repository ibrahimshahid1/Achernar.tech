/*
 * ActionRegistry (redesign plan 5.6).
 *
 * Every hardware action the UI can send, with what the lifecycle needs to
 * know about it: its risk class (rule 8), whether it is abort-class (rule 3),
 * which verifier reads its effect, whether `/status` can show that effect
 * late (rule 4), and whether the relay carries it.
 *
 * The daemon's `GET /api/v1/commands` stays the authority on which commands
 * exist and which the relay refuses (`CommandSpec.relay_allowed`, D12). The
 * flags here are the defaults for when that registry has not been read;
 * `relayAllowedFor` prefers the daemon's answer.
 *
 * Navigation, view and theme actions join this registry with the palette in
 * M4; `availability` and `run` take the `CapabilityContext` then, so they are
 * not part of this M3 shape.
 */

import type { CommandSpec } from "../../api/achernar";
import type { EquipmentState } from "../../types/achernar";
import { normaliseKind } from "./daemonErrors";
import type { BeginInput } from "./lifecycle";
import type { VerifierId } from "./verify";

export type Risk = "none" | "low" | "medium" | "high";

/** Palette groups. The plan's seven plus the equipment-layer kinds the daemon now serves. */
export type ActionGroup =
  | "Navigate"
  | "Camera"
  | "Mount"
  | "Focuser"
  | "Filter wheel"
  | "Guider"
  | "Equipment"
  | "View"
  | "Theme"
  | "System";

interface ActionDefBase {
  /** "camera.start_stream", "nav.observe", "view.fit". */
  id: string;
  /** "Start live view". */
  label: string;
  aliases?: readonly string[];
  group: ActionGroup;
  shortcut?: string;
  risk: Risk;
}

export interface NavigationActionDef extends ActionDefBase {
  kind: "navigation" | "ui";
}

export interface HardwareActionDef extends ActionDefBase {
  kind: "hardware";
  /**
   * `command`: a daemon command (`GET /api/v1/commands`), sent through
   * `achernarApi.command`. `direct-http`: a daemon route that is not a
   * command (autofocus, deliberately never relayed). `composite`: fans out
   * to other actions (Stop motion).
   */
  transport: "command" | "direct-http" | "composite";
  /** For `direct-http`: the route under `/api/v1`. */
  path?: string;
  /** Never gated on busy state, freshness or other in-flight commands; never duplicate-blocked (rules 2, 3). */
  abortClass: boolean;
  verifier: VerifierId;
  /** `/status` can show the effect, so an Indeterminate outcome is watched for 120 s (rule 4). */
  lateVerifiable: boolean;
  /** Default for `CommandSpec.relay_allowed` when the daemon's registry has not been read. */
  relayAllowed: boolean;
  /** What the action addresses, for duplicate blocking: same action and target (rule 2). */
  target(payload: Readonly<Record<string, unknown>>): string;
  /** `composite`: the actions sent in parallel. */
  fansOut?: readonly string[];
  /** Raises `risk` from the live state, e.g. a disconnect during an exposure (rule 8). */
  riskWhen?(payload: Readonly<Record<string, unknown>>, status: EquipmentState | null): Risk | null;
}

export type ActionDef = NavigationActionDef | HardwareActionDef;

const fixed = (target: string) => () => target;

/** `equipment_type` as the daemon names the kind; "device" when absent. */
function equipmentTarget(payload: Readonly<Record<string, unknown>>): string {
  return normaliseKind(payload.equipment_type) ?? "device";
}

const CAMERA_BUSY = new Set(["exposing", "downloading", "processing"]);

type HardwareInput = Omit<HardwareActionDef, "kind" | "transport" | "abortClass" | "lateVerifiable" | "relayAllowed" | "target">
  & Partial<Pick<HardwareActionDef, "transport" | "abortClass" | "lateVerifiable" | "relayAllowed">>
  & { target: string | HardwareActionDef["target"] };

function hardware(def: HardwareInput): HardwareActionDef {
  return {
    ...def,
    kind: "hardware",
    transport: def.transport ?? "command",
    abortClass: def.abortClass ?? false,
    lateVerifiable: def.lateVerifiable ?? false,
    relayAllowed: def.relayAllowed ?? true,
    target: typeof def.target === "string" ? fixed(def.target) : def.target,
  };
}

/**
 * The hardware actions. Names match the daemon's `relay_commands.rs`
 * registry; the GET reads it also publishes (`equipment.status`,
 * `camera.parameters`, descriptors, `camera.snapshot`) are not commands and
 * have no lifecycle.
 */
export const HARDWARE_ACTIONS: readonly HardwareActionDef[] = [
  // ── Equipment ──
  hardware({
    id: "equipment.connect", label: "Connect device", group: "Equipment", risk: "low",
    verifier: "equipment.connect", lateVerifiable: true, target: equipmentTarget,
  }),
  hardware({
    id: "equipment.disconnect", label: "Disconnect device", group: "Equipment", risk: "low",
    verifier: "equipment.disconnect", lateVerifiable: true, target: equipmentTarget,
    // "Disconnecting during an exposure" is the plan's High example.
    riskWhen: (payload, status) =>
      normaliseKind(payload.equipment_type) === "camera"
        && (CAMERA_BUSY.has(status?.camera?.status ?? "") || status?.camera?.exposing === true)
        ? "high" : null,
  }),
  hardware({
    id: "equipment.discover", label: "Scan for devices", aliases: ["discover", "scan"], group: "Equipment", risk: "low",
    verifier: "response",
    target: (payload) => `discover:${normaliseKind(payload.equipment_type) ?? "all"}`,
  }),
  hardware({
    id: "equipment.estop", label: "Emergency stop (all devices)", aliases: ["estop", "e-stop"], group: "Equipment", risk: "low",
    verifier: "equipment.estop", abortClass: true, target: "rig",
  }),
  hardware({
    id: "equipment.clear_resume_block", label: "Clear resume block", group: "Equipment", risk: "high",
    verifier: "equipment.clear_resume_block",
    target: (payload) => `resume_block:${typeof payload.id === "string" ? payload.id : "?"}`,
  }),

  // ── Camera ──
  hardware({
    id: "camera.set_parameter", label: "Set camera control", group: "Camera", risk: "low",
    verifier: "camera.set_parameter",
    target: (payload) => `camera:${typeof payload.name === "string" ? payload.name : "?"}`,
  }),
  hardware({
    id: "camera.start_stream", label: "Start live view", aliases: ["preview", "liveview"], group: "Camera", risk: "low",
    verifier: "camera.start_stream", lateVerifiable: true, target: "camera",
  }),
  hardware({
    id: "camera.stop_stream", label: "Stop live view", group: "Camera", risk: "low",
    verifier: "camera.stream_stopped", lateVerifiable: true, target: "camera",
  }),
  hardware({
    // The daemon's idempotent stop. It cannot abort an exposure (409
    // exposure_abort_unsupported), so its label never says "Abort" (plan 4.4).
    id: "camera.abort", label: "Stop live view (even with no camera)", group: "Camera", risk: "low",
    verifier: "camera.stream_stopped", lateVerifiable: true, target: "camera",
  }),
  hardware({
    id: "camera.abort_exposure", label: "Abort exposure", group: "Camera", risk: "low",
    verifier: "camera.abort_exposure", abortClass: true, target: "camera",
  }),
  hardware({
    id: "camera.capture", label: "Capture frame", aliases: ["expose", "shoot"], group: "Camera", risk: "low",
    verifier: "camera.capture", target: "camera",
  }),

  // ── Mount ──
  hardware({ id: "mount.slew", label: "Slew to coordinates", aliases: ["goto"], group: "Mount", risk: "medium", verifier: "none", target: "mount" }),
  hardware({ id: "mount.center", label: "Center target", group: "Mount", risk: "medium", verifier: "none", target: "mount" }),
  hardware({ id: "mount.sync", label: "Sync mount position", group: "Mount", risk: "high", verifier: "mount.sync", target: "mount" }),
  hardware({
    id: "mount.set_tracking", label: "Set tracking", group: "Mount", risk: "low",
    verifier: "mount.set_tracking", lateVerifiable: true, target: "mount",
  }),
  hardware({ id: "mount.set_tracking_rate", label: "Set tracking rate", group: "Mount", risk: "low", verifier: "mount.set_tracking_rate", target: "mount" }),
  hardware({ id: "mount.set_guide_rates", label: "Set guide rates", group: "Mount", risk: "medium", verifier: "mount.set_guide_rates", target: "mount" }),
  hardware({ id: "mount.park", label: "Park mount", group: "Mount", risk: "medium", verifier: "mount.park", target: "mount" }),
  hardware({ id: "mount.unpark", label: "Unpark mount", group: "Mount", risk: "medium", verifier: "mount.unpark", target: "mount" }),
  hardware({ id: "mount.find_home", label: "Find mount home", group: "Mount", risk: "medium", verifier: "mount.find_home", target: "mount" }),
  hardware({ id: "mount.site_sync", label: "Sync site with mount", group: "Mount", risk: "high", verifier: "none", target: "mount" }),
  hardware({
    // D12: jog and pulse guide are unsafe at relay latency; the daemon publishes them direct-only.
    id: "mount.move_axis", label: "Jog mount axis", group: "Mount", risk: "medium", verifier: "none", relayAllowed: false,
    target: (payload) => `mount:axis${typeof payload.axis === "number" ? payload.axis : "?"}`,
  }),
  hardware({ id: "mount.pulse_guide", label: "Send guide pulse", group: "Mount", risk: "medium", verifier: "none", relayAllowed: false, target: "mount" }),
  hardware({
    id: "mount.abort", label: "Stop mount motion", group: "Mount", risk: "low",
    verifier: "abort-report", abortClass: true, target: "mount",
  }),

  // ── Focuser ──
  hardware({ id: "focuser.move_relative", label: "Nudge focuser", group: "Focuser", risk: "low", verifier: "focuser.move_relative", target: "focuser" }),
  hardware({ id: "focuser.move_absolute", label: "Move focuser to position", group: "Focuser", risk: "low", verifier: "focuser.move_absolute", target: "focuser" }),
  hardware({ id: "focuser.set_tempcomp", label: "Set temperature compensation", group: "Focuser", risk: "low", verifier: "focuser.set_tempcomp", target: "focuser" }),
  hardware({ id: "focuser.sync", label: "Sync focuser position", group: "Focuser", risk: "high", verifier: "focuser.position_set", target: "focuser" }),
  hardware({ id: "focuser.set_position", label: "Declare focuser position", group: "Focuser", risk: "high", verifier: "focuser.position_set", target: "focuser" }),
  hardware({
    id: "focuser.abort", label: "Stop focuser", group: "Focuser", risk: "low",
    verifier: "focuser.abort", abortClass: true, target: "focuser",
  }),
  hardware({
    // Daemon HTTP only, never relayed (relay_commands.rs, "Why focus.* is not here").
    id: "focus.run", label: "Start autofocus", aliases: ["autofocus", "af"], group: "Focuser", risk: "medium",
    transport: "direct-http", path: "focus/run", verifier: "focus.run", relayAllowed: false, target: "focus",
  }),
  hardware({
    // The plan's `focus/abort`. Sent even when this tab did not start a sweep (plan 5.4).
    id: "focus.abort", label: "Stop autofocus", group: "Focuser", risk: "low",
    transport: "direct-http", path: "focus/abort", verifier: "none", abortClass: true, relayAllowed: false, target: "focus",
  }),

  // ── Filter wheel ──
  hardware({ id: "filter_wheel.change", label: "Change filter", group: "Filter wheel", risk: "low", verifier: "filter_wheel.change", target: "filter_wheel" }),
  hardware({ id: "filter_wheel.import_seed", label: "Import filter seeds", group: "Filter wheel", risk: "medium", verifier: "response", target: "filter_wheel" }),
  hardware({
    // D19 abort path: cancels the handshake; the wheel itself has no halt.
    id: "filter_wheel.abort", label: "Cancel filter change", group: "Filter wheel", risk: "low",
    verifier: "abort-report", abortClass: true, target: "filter_wheel",
  }),

  // ── Guider ──
  hardware({ id: "guider.start", label: "Start guiding", group: "Guider", risk: "medium", verifier: "guider.start", target: "guider" }),
  hardware({ id: "guider.pause", label: "Pause guiding", group: "Guider", risk: "low", verifier: "guider.pause", target: "guider" }),
  hardware({ id: "guider.resume", label: "Resume guiding", group: "Guider", risk: "low", verifier: "guider.resume", target: "guider" }),
  hardware({ id: "guider.dither", label: "Dither", group: "Guider", risk: "low", verifier: "none", target: "guider" }),
  hardware({
    // D19: "never refused while PHD2 answers".
    id: "guider.stop", label: "Stop guiding", group: "Guider", risk: "low",
    verifier: "guider.stop", abortClass: true, target: "guider",
  }),

  // ── COC shadow model (research preview; never a control signal) ──
  hardware({ id: "coc.configure", label: "Configure COC shadow inference", group: "System", risk: "low", verifier: "response", target: "coc" }),
  hardware({ id: "coc.freeze_sample", label: "Freeze COC sample", group: "System", risk: "low", verifier: "response", target: "coc" }),
  hardware({ id: "coc.save_sample", label: "Save COC sample", group: "System", risk: "low", verifier: "response", target: "coc" }),

  // ── Stop motion (plan 5.4 item 12) ──
  hardware({
    id: "motion.stop", label: "Stop motion (mount, focuser, autofocus)", aliases: ["stop", "halt"], group: "System",
    shortcut: "Ctrl/Cmd+.", risk: "low", transport: "composite",
    fansOut: ["mount.abort", "focuser.abort", "focus.abort"],
    verifier: "none", abortClass: true, target: "motion",
  }),
];

export class ActionRegistry {
  private readonly defs = new Map<string, ActionDef>();

  constructor(defs: Iterable<ActionDef> = []) {
    for (const def of defs) this.register(def);
  }

  /** Adds an action. A duplicate id is a programming error and throws. */
  register(def: ActionDef): this {
    if (this.defs.has(def.id)) throw new Error(`ActionRegistry: "${def.id}" is already registered.`);
    this.defs.set(def.id, def);
    return this;
  }

  has(id: string): boolean {
    return this.defs.has(id);
  }

  get(id: string): ActionDef | undefined {
    return this.defs.get(id);
  }

  /** The hardware action, or undefined for unknown ids and non-hardware actions. */
  hardware(id: string): HardwareActionDef | undefined {
    const def = this.defs.get(id);
    return def?.kind === "hardware" ? def : undefined;
  }

  /** All actions in registration order, optionally narrowed. */
  list(filter: { kind?: ActionDef["kind"]; group?: ActionGroup; abortClass?: boolean } = {}): ActionDef[] {
    return [...this.defs.values()].filter((def) =>
      (filter.kind === undefined || def.kind === filter.kind)
      && (filter.group === undefined || def.group === filter.group)
      && (filter.abortClass === undefined || (def.kind === "hardware" && def.abortClass === filter.abortClass)));
  }

  /** Case-insensitive match on id, label and aliases; label-prefix matches first. The palette ranks on top of this. */
  search(query: string): ActionDef[] {
    const q = query.trim().toLowerCase();
    if (!q) return this.list();
    const scored: Array<{ def: ActionDef; score: number }> = [];
    for (const def of this.defs.values()) {
      const label = def.label.toLowerCase();
      const fields = [label, def.id.toLowerCase(), ...(def.aliases ?? []).map((a) => a.toLowerCase())];
      const score = label.startsWith(q) ? 0 : fields.some((f) => f.startsWith(q)) ? 1 : fields.some((f) => f.includes(q)) ? 2 : -1;
      if (score >= 0) scored.push({ def, score });
    }
    return scored.sort((a, b) => a.score - b.score).map((s) => s.def);
  }
}

/** The app's registry. Navigation and view actions are added in M4. */
export const actionRegistry = new ActionRegistry(HARDWARE_ACTIONS);

/** The daemon's published `relay_allowed` wins over the static default. */
export function relayAllowedFor(def: HardwareActionDef, spec?: Pick<CommandSpec, "relay_allowed"> | null): boolean {
  if (def.transport === "direct-http") return false;
  return spec?.relay_allowed ?? def.relayAllowed;
}

/** The risk class for this payload and state (rule 8). */
export function riskFor(def: HardwareActionDef, payload: Readonly<Record<string, unknown>>, status: EquipmentState | null): Risk {
  return def.riskWhen?.(payload, status) ?? def.risk;
}

/** What the lifecycle store needs to begin a record for this action. */
export function commandInput(
  def: HardwareActionDef,
  payload: Readonly<Record<string, unknown>> = {},
  subject?: string | null,
): BeginInput {
  return {
    action: def.id,
    target: def.target(payload),
    payload,
    subject: subject ?? null,
    abortClass: def.abortClass,
    lateVerifiable: def.lateVerifiable,
  };
}
