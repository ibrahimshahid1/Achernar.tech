/*
 * Status colour classes (redesign plan 4.2). Kept in this directory because
 * Tailwind only scans the redesign's own folders (src/styles/index.css
 * @source), so class strings in src/lib would never be generated.
 *
 * Colour is one of three channels: every use pairs it with a glyph shape and
 * a text label. Qualifiers Unknown, Unsupported and Not configured are
 * fg-tertiary; Stale takes the Caution colour.
 */

import type { StatusLevel } from "@/lib/status/vocabulary";

/** Glyph colour (`currentColor`) per level. Labels stay `text-fg` (plan 3.3, Night text rule). */
export const LEVEL_TEXT: Readonly<Record<StatusLevel, string>> = {
  off: "text-status-off",
  standby: "text-status-standby",
  normal: "text-status-normal",
  active: "text-status-active",
  caution: "text-status-caution",
  serious: "text-status-serious",
  critical: "text-status-critical",
  unknown: "text-fg-tertiary",
  stale: "text-status-caution",
  unsupported: "text-fg-tertiary",
  "not-configured": "text-fg-tertiary",
};

/** Tint fills: banners and selected rows only (plan 4.8). */
export const LEVEL_TINT: Readonly<Record<StatusLevel, string>> = {
  off: "bg-tint-off",
  standby: "bg-tint-standby",
  normal: "bg-tint-normal",
  active: "bg-tint-active",
  caution: "bg-tint-caution",
  serious: "bg-tint-serious",
  critical: "bg-tint-critical",
  unknown: "bg-tint-off",
  stale: "bg-tint-caution",
  unsupported: "bg-tint-off",
  "not-configured": "bg-tint-off",
};

/** The 2 px start bar of a banner, in the status colour. */
export const LEVEL_BAR: Readonly<Record<StatusLevel, string>> = {
  off: "border-l-status-off",
  standby: "border-l-status-standby",
  normal: "border-l-status-normal",
  active: "border-l-status-active",
  caution: "border-l-status-caution",
  serious: "border-l-status-serious",
  critical: "border-l-status-critical",
  unknown: "border-l-fg-tertiary",
  stale: "border-l-status-caution",
  unsupported: "border-l-fg-tertiary",
  "not-configured": "border-l-fg-tertiary",
};

/** The visible focus indicator required by plan 1.3 and 3.12. */
export const FOCUS_RING =
  "focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring";
