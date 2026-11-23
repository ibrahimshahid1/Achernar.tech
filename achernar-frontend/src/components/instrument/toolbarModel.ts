/*
 * Toolbar overflow fitting (redesign plan 7.2 "Overflows into a dropdown"). Pure and tested.
 */

export interface FitOptions {
  /** Gap between items in px. */
  gap: number;
  /** Width of the overflow ("More") trigger in px. */
  moreWidth: number;
}

/**
 * Which items stay in the bar for the available width. Items keep their
 * order; when they do not all fit, room is reserved for the overflow trigger,
 * pinned items are always kept, and the remaining items are kept from the
 * start until the next one would not fit (so items overflow from the end).
 * A width of 0 or less means "not measured yet": everything stays visible.
 */
export function fitToolbarItems(
  widths: readonly number[],
  pinned: readonly boolean[],
  available: number,
  { gap, moreWidth }: FitOptions,
): boolean[] {
  const n = widths.length;
  const all = widths.map(() => true);
  if (n === 0 || !(available > 0)) return all;
  const total = widths.reduce((sum, w) => sum + w, 0) + gap * Math.max(0, n - 1);
  if (total <= available) return all;

  const visible = widths.map((_, i) => Boolean(pinned[i]));
  let used = moreWidth;
  for (let i = 0; i < n; i++) if (visible[i]) used += widths[i] + gap;
  for (let i = 0; i < n; i++) {
    if (visible[i]) continue;
    const next = used + widths[i] + gap;
    if (next > available) break;
    visible[i] = true;
    used = next;
  }
  return visible;
}
