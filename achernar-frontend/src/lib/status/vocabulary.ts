/*
 * Status vocabulary (redesign plan 4.1, 4.2, 4.7).
 *
 * Seven severities, ranked for roll-up, and four data qualifiers that do not
 * escalate a roll-up, except Stale, which counts as Caution. The per-source
 * mappers from section 4.3 (camera activity, link, observation, ...) arrive
 * in M3 next to this file and return these levels.
 */

export const SEVERITIES = ["off", "standby", "normal", "active", "caution", "serious", "critical"] as const;
export type Severity = (typeof SEVERITIES)[number];

export const QUALIFIERS = ["unknown", "stale", "unsupported", "not-configured"] as const;
export type Qualifier = (typeof QUALIFIERS)[number];

/** Anything a StatusGlyph or StatusChip can show. */
export type StatusLevel = Severity | Qualifier;

/** Roll-up rank per severity (plan 4.2). */
export const SEVERITY_RANK: Readonly<Record<Severity, number>> = {
  off: 0,
  standby: 1,
  normal: 2,
  active: 3,
  caution: 4,
  serious: 5,
  critical: 6,
};

/** The default display word for each level. Callers usually pass a more specific label. */
export const LEVEL_LABEL: Readonly<Record<StatusLevel, string>> = {
  off: "Off",
  standby: "Standby",
  normal: "Normal",
  active: "Active",
  caution: "Caution",
  serious: "Serious",
  critical: "Critical",
  unknown: "Unknown",
  stale: "Stale",
  unsupported: "Unsupported",
  "not-configured": "Not configured",
};

const SEVERITY_SET: ReadonlySet<string> = new Set(SEVERITIES);
const QUALIFIER_SET: ReadonlySet<string> = new Set(QUALIFIERS);

export function isSeverity(level: unknown): level is Severity {
  return typeof level === "string" && SEVERITY_SET.has(level);
}

export function isQualifier(level: unknown): level is Qualifier {
  return typeof level === "string" && QUALIFIER_SET.has(level);
}

export function isStatusLevel(level: unknown): level is StatusLevel {
  return isSeverity(level) || isQualifier(level);
}

/**
 * The roll-up rank of a level. Stale ranks as Caution; Unknown, Unsupported
 * and Not configured have no rank and never escalate a roll-up (plan 4.7).
 */
export function rankOf(level: StatusLevel): number | null {
  if (isSeverity(level)) return SEVERITY_RANK[level];
  return level === "stale" ? SEVERITY_RANK.caution : null;
}

/** Caution and above, Stale included. Night sets these labels at weight 600 (plan 4.2, rule 7). */
export function isElevated(level: StatusLevel): boolean {
  const rank = rankOf(level);
  return rank !== null && rank >= SEVERITY_RANK.caution;
}

/** When nothing ranked is present, the qualifier that best describes the set. */
const UNRANKED_PRECEDENCE: readonly Qualifier[] = ["unknown", "unsupported", "not-configured"];

/**
 * The level a subsystem chip shows for everything beneath it: the highest
 * ranked level (Astral rule). Stale counts as Caution; on a tie the plain
 * Caution wins, so a Stale glyph appears only when staleness is the worst
 * thing present. Unranked qualifiers never outrank a severity; if nothing
 * ranked is present, Unknown beats Unsupported beats Not configured.
 * `null` and `undefined` entries are skipped. An empty set gives `null`.
 */
export function rollUp(levels: Iterable<StatusLevel | null | undefined>): StatusLevel | null {
  let best: StatusLevel | null = null;
  let bestRank = -1;
  const seen = new Set<StatusLevel>();
  for (const level of levels) {
    if (level === null || level === undefined) continue;
    seen.add(level);
    const rank = rankOf(level);
    if (rank === null) continue;
    if (rank > bestRank || (rank === bestRank && best === "stale" && level === "caution")) {
      best = level;
      bestRank = rank;
    }
  }
  if (best !== null) return best;
  for (const qualifier of UNRANKED_PRECEDENCE) if (seen.has(qualifier)) return qualifier;
  return null;
}
