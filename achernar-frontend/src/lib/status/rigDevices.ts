import type { DiscoverableEquipment } from "@/api/achernar";
import type { DeviceBlockCommon, DeviceHealthEntry, EquipmentState, LinkState } from "@/types/achernar";

/** A device kind the console lists, with where its status and health live. */
export interface DeviceKindSpec {
    kind: DiscoverableEquipment;
    label: string;
    /** The `/status` block key. The guider is `guiding` in telemetry too. */
    statusKey: "camera" | "mount" | "focuser" | "filter_wheel" | "guiding" | "weather" | "safety_monitor";
    /** The `device_health` key (the daemon's DeviceKind serde name). */
    healthKey: string;
    /** Discovery: a local bus scan, an explicit Alpaca server, or none (PHD2 is addressed). */
    discovery: "bus" | "alpaca" | "none";
}

/** The Tier 1 device list (§2.12), in NINA's connect order after the camera. */
export const DEVICE_KINDS: readonly DeviceKindSpec[] = [
    { kind: "camera", label: "Camera", statusKey: "camera", healthKey: "camera", discovery: "bus" },
    { kind: "filter_wheel", label: "Filter wheel", statusKey: "filter_wheel", healthKey: "filter_wheel", discovery: "alpaca" },
    { kind: "focuser", label: "Focuser", statusKey: "focuser", healthKey: "focuser", discovery: "alpaca" },
    { kind: "mount", label: "Mount", statusKey: "mount", healthKey: "mount", discovery: "alpaca" },
    { kind: "guider", label: "Guider", statusKey: "guiding", healthKey: "guider", discovery: "none" },
    { kind: "weather", label: "Weather", statusKey: "weather", healthKey: "weather", discovery: "alpaca" },
    { kind: "safety_monitor", label: "Safety monitor", statusKey: "safety_monitor", healthKey: "safety_monitor", discovery: "alpaca" },
];

export function kindSpec(kind: DiscoverableEquipment): DeviceKindSpec | undefined {
    return DEVICE_KINDS.find((spec) => spec.kind === kind);
}

/** The status block for a kind, whatever key the daemon uses for it. */
export function deviceBlock(state: EquipmentState | undefined, spec: DeviceKindSpec): DeviceBlockCommon | null | undefined {
    if (!state) return undefined;
    if (spec.statusKey === "guiding") return state.guiding ?? state.guider;
    return state[spec.statusKey] as DeviceBlockCommon | null | undefined;
}

const LINK_STATES: readonly LinkState[] = ["connecting", "ready", "degraded", "lost", "disconnected"];

/**
 * The worker's link state (§2.8): the block's `link_state`, else the
 * registry's `device_health[kind].state`. A block's own `state` is not used,
 * because the guiding block's `state` is PHD2's AppState.
 */
export function deviceLinkState(device: DeviceBlockCommon | null | undefined, health: DeviceHealthEntry | null | undefined): LinkState | null {
    const raw = device?.link_state ?? health?.state ?? null;
    return raw && LINK_STATES.includes(raw) ? raw : null;
}
