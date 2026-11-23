/*
 * Test helper for the status mappers: the chip text with the fixed thin
 * spaces (U+202F, U+00A0) written as plain spaces, so table rows can quote
 * the plan's display words exactly.
 */

import { statusText, type StatusView } from "./statusView";

export function plainText(view: StatusView, now?: number): string {
  return statusText(view, now).replace(/[\u00A0\u202F]/g, " ");
}

/** The level and plain text of a view, for one-line table assertions. */
export function chip(view: StatusView, now?: number): [StatusView["level"], string] {
  return [view.level, plainText(view, now)];
}
