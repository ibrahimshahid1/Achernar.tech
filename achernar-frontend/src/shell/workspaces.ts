/*
 * The workspaces and their routes (redesign plan 5.1, 5.2, 5.3).
 *
 * One list drives the sidebar, the rail, the bottom nav, the More sheet, the
 * compact-height nav sheet, the palette's navigation actions and the G
 * chords, so they never disagree.
 */

import { Aperture, CalendarClock, Cpu, Gauge, Library, Plug, Settings, Stethoscope, type LucideIcon } from "lucide-react";

export type WorkspaceId = "overview" | "observe" | "plan" | "library" | "equipment" | "intelligence" | "diagnostics";

export type NavGroup = "Operate" | "Data" | "System";

export interface WorkspaceDef {
  id: WorkspaceId;
  label: string;
  path: string;
  icon: LucideIcon;
  group: NavGroup;
  /** A Planned entry (plan 5.1): a link to its notice, never a disabled control. */
  planned: boolean;
  /** The second key of its G chord (plan 5.7). */
  chord: string;
  /** Shown under the title where there is room ("Automation & models"). */
  subtitle?: string;
  /**
   * The 56 px rail's label: soft hyphens (U+00AD) let a long word break
   * onto two lines with a hyphen. 11 px "Diagnostics" is 61 px wide.
   */
  railLabel: string;
}

export const WORKSPACES: readonly WorkspaceDef[] = [
  { id: "overview", label: "Overview", railLabel: "Over\u00ADview", path: "/overview", icon: Gauge, group: "Operate", planned: false, chord: "H" },
  { id: "observe", label: "Observe", railLabel: "Observe", path: "/observe", icon: Aperture, group: "Operate", planned: false, chord: "O" },
  { id: "plan", label: "Plan", railLabel: "Plan", path: "/plan", icon: CalendarClock, group: "Operate", planned: false, chord: "P" },
  { id: "library", label: "Library", railLabel: "Library", path: "/library", icon: Library, group: "Data", planned: false, chord: "L" },
  { id: "equipment", label: "Equipment", railLabel: "Equip\u00ADment", path: "/equipment", icon: Plug, group: "System", planned: false, chord: "E" },
  {
    id: "intelligence", label: "Intelligence", railLabel: "Intelli\u00ADgence", path: "/intelligence", icon: Cpu, group: "System", planned: false, chord: "I",
    subtitle: "Automation & models",
  },
  { id: "diagnostics", label: "Diagnostics", railLabel: "Diag\u00ADnostics", path: "/diagnostics", icon: Stethoscope, group: "System", planned: false, chord: "D" },
];

export const NAV_GROUPS: readonly NavGroup[] = ["Operate", "Data", "System"];

export const SETTINGS_ENTRY = { label: "Settings", path: "/settings", icon: Settings } as const;

/** Where `/` goes when nothing was stored (plan 5.2). */
export const DEFAULT_WORKSPACE = "/overview";

export function workspaceById(id: WorkspaceId): WorkspaceDef {
  return WORKSPACES.find((w) => w.id === id)!;
}

/** The workspace a path belongs to, if any. */
export function workspaceOf(pathname: string): WorkspaceDef | null {
  return WORKSPACES.find((w) => pathname === w.path || pathname.startsWith(`${w.path}/`)) ?? null;
}

/** Paths `/` may return to (plan 5.2): a workspace, never Settings or a 404. */
export function isWorkspacePath(pathname: string): boolean {
  const ws = workspaceOf(pathname);
  if (!ws) return false;
  if (ws.id === "observe") return pathname === "/observe" || pathname === "/observe/focus";
  if (ws.id === "intelligence") return pathname === "/intelligence" || pathname === "/intelligence/cloud";
  if (ws.id === "diagnostics") return pathname === "/diagnostics" || pathname === "/diagnostics/activity";
  if (ws.id === "plan" || ws.id === "library" || ws.id === "overview") return pathname === ws.path;
  return true;
}

/** The stored last workspace if it is still a workspace route, else the default. */
export function resolveHome(lastWorkspace: string | null | undefined): string {
  return lastWorkspace && isWorkspacePath(lastWorkspace) ? lastWorkspace : DEFAULT_WORKSPACE;
}

const EQUIPMENT_KIND_LABEL: Readonly<Record<string, string>> = {
  camera: "Camera",
  mount: "Mount",
  focuser: "Focuser",
  "filter-wheel": "Filter wheel",
  guider: "Guider",
  weather: "Weather",
  "safety-monitor": "Safety monitor",
};

export function equipmentKindLabel(kind: string | undefined): string | null {
  if (!kind) return null;
  return EQUIPMENT_KIND_LABEL[kind] ?? null;
}

export interface WorkspaceTitle {
  title: string;
  /** "Focus" for "Observe › Focus". */
  mode: string | null;
}

/** The header's workspace title and mode for a path (plan 5.4 item 4). */
export function workspaceTitle(pathname: string): WorkspaceTitle {
  if (pathname === "/observe/focus") return { title: "Observe", mode: "Focus" };
  if (pathname === "/observe") return { title: "Observe", mode: "Live" };
  if (pathname === "/settings") return { title: "Settings", mode: null };
  if (pathname.startsWith("/equipment/")) {
    const kind = pathname.slice("/equipment/".length).split("/")[0];
    return { title: "Equipment", mode: equipmentKindLabel(kind) ?? kind };
  }
  if (pathname === "/intelligence/cloud") return { title: "Intelligence", mode: "Cloud validation" };
  if (pathname === "/diagnostics/activity") return { title: "Diagnostics", mode: "Activity" };
  const ws = workspaceOf(pathname);
  if (ws && (pathname === ws.path)) return { title: ws.label, mode: null };
  return { title: "Not found", mode: null };
}
