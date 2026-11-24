/*
 * Keyboard shortcuts (redesign plan 5.7, 9.4; WCAG 2.1.4).
 *
 * One dispatcher for the whole app. The shell registers the global keys;
 * a workspace registers pane-scoped keys with `scope` (they fire only while
 * focus is inside that element) and unregisters them on unmount.
 *
 * Key specs: "Mod+K" (Ctrl or Cmd), "Mod+.", "Shift+N", "?", "Escape", and
 * two-step chords written with a space: "G H".
 *
 * Rules:
 * - A character shortcut (printable keys only, with or without Shift: "?",
 *   the G chords, "Shift+N") never fires while focus is in an editable
 *   element (`isEditableTarget`), nor while Settings › Keyboard ›
 *   Character-key shortcuts is off. Modifier chords and Esc always stay.
 * - Modifier chords are handled in the capture phase on window and stop
 *   propagation, so a workspace that swallows keys (or crashes) cannot block
 *   Ctrl/Cmd+. (Stop motion), and no second listener toggles twice.
 * - Character keys and Esc are handled in the bubble phase and skipped when
 *   an element handler already called preventDefault: a Radix overlay
 *   closes on Esc first, and a viewport that owns a key keeps it.
 * - Held keys do not repeat a shortcut unless the binding allows it.
 *
 * Pure apart from `attach`: `handle` takes the event and the phase, so the
 * tests drive it with plain objects.
 */

import { useEffect, useRef } from "react";
import { usePrefs } from "../theme/prefs";

// ── The editable-element guard ───────────────────────────────────────────

/** Input types that take no typed text: a character key there cannot be typing. */
const NON_TEXT_INPUTS: ReadonlySet<string> = new Set([
  "button", "checkbox", "color", "file", "hidden", "image", "radio", "range", "reset", "submit",
]);

/** Roles whose element consumes printable keys: text entry, or typeahead in an open list or menu. */
const EDITABLE_ROLES = '[role="textbox"],[role="searchbox"],[role="combobox"],[role="listbox"],[role="spinbutton"],[role="menu"],[role="menubar"]';

const CONTENT_EDITABLE = '[contenteditable=""],[contenteditable="true"],[contenteditable="plaintext-only"]';

function asElement(target: EventTarget | null | undefined): Element | null {
  if (!target || typeof (target as Element).closest !== "function") return null;
  return target as Element;
}

/**
 * Focus is somewhere typing goes: an input that takes text, a textarea, a
 * select, a contenteditable region, or an open listbox, combobox or menu
 * (plan 5.7). Typing "NGC 7000" there must not toggle Night.
 */
export function isEditableTarget(target: EventTarget | null | undefined): boolean {
  const el = asElement(target);
  if (!el) return false;
  const tag = el.tagName.toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const type = (el.getAttribute("type") ?? "text").toLowerCase();
    return !NON_TEXT_INPUTS.has(type);
  }
  if (el.closest(CONTENT_EDITABLE)) return true;
  return el.closest(EDITABLE_ROLES) !== null;
}

// ── Key specs ────────────────────────────────────────────────────────────

export interface KeyStep {
  /** Lower-case for letters; the character or key name otherwise ("?", ".", "escape"). */
  key: string;
  /** Ctrl or Cmd. */
  mod: boolean;
  shift: boolean;
  alt: boolean;
}

const NAMED: Readonly<Record<string, string>> = {
  esc: "escape",
  escape: "escape",
  enter: "enter",
  space: " ",
  tab: "tab",
  arrowup: "arrowup",
  arrowdown: "arrowdown",
  arrowleft: "arrowleft",
  arrowright: "arrowright",
  plus: "+",
};

function parseStep(spec: string): KeyStep {
  // "Mod++" and "Mod+." keep their last character as the key.
  const parts = spec.length > 1 && spec.endsWith("+") ? [...spec.slice(0, -2).split("+"), "+"] : spec.split("+");
  const raw = parts.pop() ?? "";
  const step: KeyStep = { key: "", mod: false, shift: false, alt: false };
  for (const part of parts) {
    const p = part.trim().toLowerCase();
    if (p === "mod" || p === "ctrl" || p === "cmd" || p === "meta" || p === "control") step.mod = true;
    else if (p === "shift") step.shift = true;
    else if (p === "alt" || p === "option") step.alt = true;
  }
  step.key = NAMED[raw.toLowerCase()] ?? raw.toLowerCase();
  return step;
}

/** "G H" → two steps; "Mod+K" → one. */
export function parseKeys(keys: string): KeyStep[] {
  return keys.trim().split(/\s+/).map(parseStep);
}

const isLetter = (key: string) => /^[a-z]$/.test(key);
const isPrintable = (key: string) => key.length === 1;

/**
 * Made only of printable characters, with or without Shift (plan 5.7): the
 * shortcuts the editable guard and the character-key setting govern.
 */
export function isCharacterShortcut(keys: string | readonly KeyStep[]): boolean {
  const steps = typeof keys === "string" ? parseKeys(keys) : keys;
  return steps.length > 0 && steps.every((s) => !s.mod && !s.alt && isPrintable(s.key));
}

/** The subset of KeyboardEvent the dispatcher reads. */
export interface KeyEventLike {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
  repeat?: boolean;
  isComposing?: boolean;
  defaultPrevented?: boolean;
  target: EventTarget | null;
  preventDefault(): void;
  stopPropagation(): void;
}

const MODIFIER_KEYS: ReadonlySet<string> = new Set(["Shift", "Control", "Meta", "Alt", "AltGraph", "CapsLock", "Fn", "OS"]);

/** Whether one key press matches one step. Shift is significant for letters and named keys only. */
export function matchesStep(step: KeyStep, event: Pick<KeyEventLike, "key" | "ctrlKey" | "metaKey" | "altKey" | "shiftKey">): boolean {
  const mod = event.ctrlKey || event.metaKey;
  if (mod !== step.mod || event.altKey !== step.alt) return false;
  if (event.key.toLowerCase() !== step.key) return false;
  // "?" needs Shift on a US layout and not on others: punctuation ignores it.
  if (isLetter(step.key) || !isPrintable(step.key)) return event.shiftKey === step.shift;
  return true;
}

// ── Display ──────────────────────────────────────────────────────────────

export function isMacPlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  const nav = navigator as Navigator & { userAgentData?: { platform?: string } };
  const platform = nav.userAgentData?.platform ?? nav.platform ?? "";
  return /mac|iphone|ipad|ipod/i.test(platform);
}

const DISPLAY_KEY: Readonly<Record<string, string>> = { escape: "Esc", " ": "Space", enter: "Enter", tab: "Tab" };

function displayStep(step: KeyStep, mac: boolean): string {
  const key = DISPLAY_KEY[step.key] ?? (step.key.length === 1 ? step.key.toUpperCase() : step.key);
  const parts: string[] = [];
  if (step.mod) parts.push(mac ? "⌘" : "Ctrl");
  if (step.alt) parts.push(mac ? "⌥" : "Alt");
  if (step.shift) parts.push(mac ? "⇧" : "Shift");
  parts.push(key);
  return mac ? parts.join("") : parts.join("+");
}

/** "⌘K" on macOS, "Ctrl+K" elsewhere; chords as "G then H". */
export function formatShortcut(keys: string, mac: boolean = isMacPlatform()): string {
  return parseKeys(keys).map((step) => displayStep(step, mac)).join(" then ");
}

const ARIA_KEY: Readonly<Record<string, string>> = { escape: "Escape", " ": "Space", ".": "Period", "?": "?" };

/**
 * The `aria-keyshortcuts` value: "Control+K Meta+K" for a Mod chord,
 * "Shift+N", "?". Chords have no ARIA form and give the first step only.
 */
export function ariaKeyShortcuts(keys: string): string {
  const steps = parseKeys(keys);
  if (steps.length !== 1) return "";
  const step = steps[0];
  const key = ARIA_KEY[step.key] ?? (step.key.length === 1 ? step.key.toUpperCase() : step.key);
  const rest = [step.alt ? "Alt" : null, step.shift ? "Shift" : null, key].filter(Boolean).join("+");
  return step.mod ? `Control+${rest} Meta+${rest}` : rest;
}

// ── The dispatcher ───────────────────────────────────────────────────────

export interface ShortcutDef {
  /** Stable id: "palette.open", "nav.go.observe". */
  id: string;
  keys: string;
  /** What it does, for the help dialog: "Command palette". */
  label: string;
  /** Help dialog group: "Global", "Observe", ... */
  group?: string;
  /**
   * Runs the action. Returning `false` means "not handled": the key passes
   * through with no preventDefault.
   */
  run(event: KeyEventLike): void | boolean;
  /** Checked at key time. Disabled bindings let the key pass. */
  enabled?(): boolean;
  /** Pane-scoped: fires only while the event target is inside this element. Scoped bindings win over global ones. */
  scope?: Element | (() => Element | null) | null;
  /** Fire on auto-repeat (held key). Default false: a held key fires once. */
  allowRepeat?: boolean;
  /** List it in the help dialog. Default true. */
  listed?: boolean;
}

export interface Binding extends ShortcutDef {
  steps: KeyStep[];
  character: boolean;
  /** Modifier chords run in the capture phase, everything else in the bubble phase. */
  phase: "capture" | "bubble";
  order: number;
}

export interface DispatcherOptions {
  /** The character-key setting (plan 5.7). */
  characterShortcuts?: () => boolean;
  now?: () => number;
  /** How long the first key of a chord waits for the second. */
  chordTimeoutMs?: number;
}

export const CHORD_TIMEOUT_MS = 1500;

export interface ShortcutDispatcher {
  /** Adds a binding; returns its removal. A later binding with the same keys wins over an earlier one. */
  register(def: ShortcutDef): () => void;
  /** Handles one keydown in one phase; true when a binding consumed it. */
  handle(event: KeyEventLike, phase: "capture" | "bubble"): boolean;
  /** Listens on a window in both phases; returns the detach. */
  attach(target: Pick<Window, "addEventListener" | "removeEventListener">): () => void;
  /** Bindings for the help dialog, in registration order. */
  list(): Binding[];
  /** The first key of a chord waiting for its second, if any. */
  pendingChord(): KeyStep | null;
  /** Drops a pending chord. */
  reset(): void;
  /** Change listeners (registrations), for the help dialog. */
  subscribe(listener: () => void): () => void;
}

function inScope(scope: ShortcutDef["scope"], target: EventTarget | null): boolean {
  if (!scope) return true;
  const el = typeof scope === "function" ? scope() : scope;
  const node = asElement(target);
  return el !== null && node !== null && (el === node || el.contains(node));
}

export function createShortcutDispatcher(options: DispatcherOptions = {}): ShortcutDispatcher {
  const characterShortcuts = options.characterShortcuts ?? (() => true);
  const now = options.now ?? (() => Date.now());
  const chordTimeout = options.chordTimeoutMs ?? CHORD_TIMEOUT_MS;
  let bindings: Binding[] = [];
  let counter = 0;
  let pending: { step: KeyStep; at: number } | null = null;
  const listeners = new Set<() => void>();
  const notify = () => listeners.forEach((listener) => listener());

  /** Scoped first, then the most recent registration. */
  const ordered = () => [...bindings].sort((a, b) => Number(Boolean(b.scope)) - Number(Boolean(a.scope)) || b.order - a.order);

  const usable = (binding: Binding, event: KeyEventLike, editable: boolean): boolean => {
    if (binding.enabled && !binding.enabled()) return false;
    if (binding.character && (editable || !characterShortcuts())) return false;
    return inScope(binding.scope, event.target);
  };

  const fire = (binding: Binding, event: KeyEventLike): boolean => {
    if (event.repeat && !binding.allowRepeat) {
      event.preventDefault();
      return true;
    }
    const result = binding.run(event);
    if (result === false) return false;
    event.preventDefault();
    if (binding.phase === "capture") event.stopPropagation();
    return true;
  };

  const sameStep = (a: KeyStep, b: KeyStep) => a.key === b.key && a.mod === b.mod && a.shift === b.shift && a.alt === b.alt;

  const api: ShortcutDispatcher = {
    register(def) {
      const steps = parseKeys(def.keys);
      const binding: Binding = {
        ...def,
        steps,
        character: isCharacterShortcut(steps),
        phase: steps[0]?.mod ? "capture" : "bubble",
        order: ++counter,
      };
      bindings = [...bindings, binding];
      notify();
      return () => {
        bindings = bindings.filter((b) => b !== binding);
        notify();
      };
    },

    handle(event, phase) {
      if (event.isComposing) return false;
      if (MODIFIER_KEYS.has(event.key)) return false;
      if (phase === "bubble" && event.defaultPrevented) {
        pending = null;
        return false;
      }
      const editable = isEditableTarget(event.target);
      const candidates = ordered().filter((b) => b.phase === phase);

      if (phase === "bubble" && pending) {
        const first = pending.step;
        const fresh = now() - pending.at <= chordTimeout;
        pending = null;
        if (fresh) {
          for (const binding of candidates) {
            if (binding.steps.length !== 2 || !sameStep(binding.steps[0], first)) continue;
            if (!matchesStep(binding.steps[1], event) || !usable(binding, event, editable)) continue;
            return fire(binding, event);
          }
        }
      }

      for (const binding of candidates) {
        if (!matchesStep(binding.steps[0], event) || !usable(binding, event, editable)) continue;
        if (binding.steps.length === 1) return fire(binding, event);
        if (phase === "bubble" && binding.steps.length === 2 && !event.repeat) {
          pending = { step: binding.steps[0], at: now() };
          event.preventDefault();
          return true;
        }
      }
      return false;
    },

    attach(target) {
      const onCapture = (event: Event) => { api.handle(event as KeyboardEvent, "capture"); };
      const onBubble = (event: Event) => { api.handle(event as KeyboardEvent, "bubble"); };
      target.addEventListener("keydown", onCapture, true);
      target.addEventListener("keydown", onBubble, false);
      return () => {
        target.removeEventListener("keydown", onCapture, true);
        target.removeEventListener("keydown", onBubble, false);
      };
    },

    list() {
      return [...bindings].sort((a, b) => a.order - b.order);
    },

    pendingChord() {
      if (pending && now() - pending.at > chordTimeout) pending = null;
      return pending?.step ?? null;
    },

    reset() {
      pending = null;
    },

    subscribe(listener) {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
  };
  return api;
}

/** The app's dispatcher. The shell attaches it to window once. */
export const shortcuts = createShortcutDispatcher({
  characterShortcuts: () => usePrefs.getState().characterShortcuts,
});

/** Register a binding on the app's dispatcher; returns its removal. */
export function registerShortcut(def: ShortcutDef): () => void {
  return shortcuts.register(def);
}

/**
 * Register a binding for the life of a component. `run`, `enabled` and
 * `scope` may change every render; the registration follows only the keys
 * and the id.
 */
export function useShortcut(def: ShortcutDef, dispatcher: ShortcutDispatcher = shortcuts): void {
  const latest = useRef(def);
  useEffect(() => {
    latest.current = def;
  });
  const { id, keys, label, group, allowRepeat, listed } = def;
  const scoped = Boolean(def.scope);
  useEffect(() => dispatcher.register({
    id,
    keys,
    label,
    group,
    allowRepeat,
    listed,
    run: (event) => latest.current.run(event),
    enabled: () => latest.current.enabled?.() ?? true,
    scope: scoped
      ? () => {
        const scope = latest.current.scope;
        if (!scope) return null;
        return typeof scope === "function" ? scope() : scope;
      }
      : undefined,
  }), [dispatcher, id, keys, label, group, allowRepeat, listed, scoped]);
}
