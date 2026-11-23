/*
 * Daemon link (redesign plan 4.1 Link axis, 4.3 TopNav and transport rows, 4.6).
 *
 * The freshness gate stays `freshEquipmentStatus` (4 s, failed fetch,
 * `telemetry_stale`, `daemon_connected === false`); this maps its outcome and
 * the page session's history to the link chip. The 4 s alert threshold
 * (plan 4.7) belongs to the alert module, not to the chip.
 */

import { formatClock } from "@/lib/format";
import type { StatusView } from "./statusView";

export interface DaemonLinkInput {
  now: number;
  /** Epoch ms of the newest status that passed the freshness gate in this page session; `null` if none has. */
  lastFreshAt: number | null;
  /** The newest status passes the gate now. */
  fresh: boolean;
  /**
   * The newest fetch failed (network or HTTP error), or the relay answered
   * that no daemon is connected. Without a failure a non-fresh link is Stale.
   */
  failed: boolean;
  /** Epoch ms the link stopped being Live; drives the "Link lost · mm:ss" clock. Defaults to `lastFreshAt`. */
  lostAt?: number | null;
  /**
   * What was in progress at the last fresh status ("exposure", "motion",
   * "autofocus run"), or `null`. Losing the link then is Critical (plan 4.2 rule 4).
   */
  activeAtLoss?: string | null;
}

export function mapDaemonLink(input: DaemonLinkInput): StatusView {
  const { now, lastFreshAt } = input;
  if (input.fresh && lastFreshAt !== null) {
    return { level: "normal", label: "Live", age: Math.max(0, now - lastFreshAt) };
  }
  if (lastFreshAt === null) {
    // Never reached in this page session: not a loss.
    return input.failed ? { level: "off", label: "Not connected" } : { level: "active", label: "Connecting…" };
  }
  if (input.failed) {
    const detail = formatClock(now - (input.lostAt ?? lastFreshAt));
    const active = input.activeAtLoss?.trim();
    return active
      ? { level: "critical", label: `Link lost during ${active}`, detail }
      : { level: "serious", label: "Link lost", detail };
  }
  return { level: "caution", label: "Stale", age: Math.max(0, now - lastFreshAt) };
}

export type LinkTransport = "direct" | "relay";

const TRANSPORT_WORDS: Readonly<Record<LinkTransport, string>> = { direct: "direct", relay: "via relay" };

/**
 * The neutral transport label for the link chip: "Direct" or "Via relay".
 * When measurements travel differently from commands (plan 4.6), both are
 * named: "Commands via relay · measurements direct". Not a status.
 */
export function transportLabel(commands: LinkTransport, measurements?: LinkTransport | null): string {
  if (!measurements || measurements === commands) {
    const word = TRANSPORT_WORDS[commands];
    return word.charAt(0).toUpperCase() + word.slice(1);
  }
  return `Commands ${TRANSPORT_WORDS[commands]} · measurements ${TRANSPORT_WORDS[measurements]}`;
}
