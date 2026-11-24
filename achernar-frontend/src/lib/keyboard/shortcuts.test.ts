// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ariaKeyShortcuts,
  createShortcutDispatcher,
  formatShortcut,
  isCharacterShortcut,
  isEditableTarget,
  parseKeys,
  type KeyEventLike,
} from "./shortcuts";

function key(k: string, init: Partial<KeyEventLike> = {}): KeyEventLike & { prevented: boolean; stopped: boolean } {
  const event = {
    key: k,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    repeat: false,
    isComposing: false,
    defaultPrevented: false,
    target: document.body as EventTarget | null,
    prevented: false,
    stopped: false,
    preventDefault() {
      event.prevented = true;
      event.defaultPrevented = true;
    },
    stopPropagation() {
      event.stopped = true;
    },
    ...init,
  };
  return event;
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("isEditableTarget (plan 5.7)", () => {
  it("is true for text inputs, textareas, selects and contenteditable", () => {
    document.body.innerHTML = `
      <input id="text" />
      <input id="search" type="search" />
      <input id="number" type="number" />
      <textarea id="area"></textarea>
      <select id="select"><option>a</option></select>
      <div contenteditable="true"><span id="inside">x</span></div>
    `;
    for (const id of ["text", "search", "number", "area", "select", "inside"]) {
      expect(isEditableTarget(document.getElementById(id)), id).toBe(true);
    }
  });

  it("is true inside an open listbox, combobox or menu (typeahead)", () => {
    document.body.innerHTML = `
      <div role="listbox"><div role="option" id="option">a</div></div>
      <button role="combobox" id="combo">x</button>
      <div role="menu"><div role="menuitem" id="item">a</div></div>
    `;
    expect(isEditableTarget(document.getElementById("option"))).toBe(true);
    expect(isEditableTarget(document.getElementById("combo"))).toBe(true);
    expect(isEditableTarget(document.getElementById("item"))).toBe(true);
  });

  it("is false for buttons, checkboxes, ranges, links and the body", () => {
    document.body.innerHTML = `
      <button id="button">b</button>
      <input id="checkbox" type="checkbox" />
      <input id="range" type="range" />
      <a id="link" href="#">l</a>
    `;
    for (const id of ["button", "checkbox", "range", "link"]) {
      expect(isEditableTarget(document.getElementById(id)), id).toBe(false);
    }
    expect(isEditableTarget(document.body)).toBe(false);
    expect(isEditableTarget(null)).toBe(false);
    expect(isEditableTarget(window)).toBe(false);
  });
});

describe("key specs", () => {
  it("parses modifiers, chords and named keys", () => {
    expect(parseKeys("Mod+K")).toEqual([{ key: "k", mod: true, shift: false, alt: false }]);
    expect(parseKeys("Mod+.")).toEqual([{ key: ".", mod: true, shift: false, alt: false }]);
    expect(parseKeys("Shift+N")).toEqual([{ key: "n", mod: false, shift: true, alt: false }]);
    expect(parseKeys("G H")).toHaveLength(2);
    expect(parseKeys("Escape")[0].key).toBe("escape");
  });

  it("classifies character shortcuts: printable keys, with or without Shift", () => {
    expect(isCharacterShortcut("?")).toBe(true);
    expect(isCharacterShortcut("G O")).toBe(true);
    expect(isCharacterShortcut("Shift+N")).toBe(true);
    expect(isCharacterShortcut("Mod+K")).toBe(false);
    expect(isCharacterShortcut("Mod+.")).toBe(false);
    expect(isCharacterShortcut("Escape")).toBe(false);
  });

  it("formats for display and for aria-keyshortcuts", () => {
    expect(formatShortcut("Mod+K", true)).toBe("⌘K");
    expect(formatShortcut("Mod+K", false)).toBe("Ctrl+K");
    expect(formatShortcut("G H", false)).toBe("G then H");
    expect(formatShortcut("Shift+N", false)).toBe("Shift+N");
    expect(ariaKeyShortcuts("Mod+K")).toBe("Control+K Meta+K");
    expect(ariaKeyShortcuts("Mod+.")).toBe("Control+Period Meta+Period");
    expect(ariaKeyShortcuts("Shift+N")).toBe("Shift+N");
    expect(ariaKeyShortcuts("G H")).toBe("");
  });
});

describe("the dispatcher", () => {
  it("runs modifier chords in the capture phase and stops propagation", () => {
    const d = createShortcutDispatcher();
    const run = vi.fn();
    d.register({ id: "palette", keys: "Mod+K", label: "Palette", run });
    const bubble = key("k", { ctrlKey: true });
    expect(d.handle(bubble, "bubble")).toBe(false);
    const capture = key("k", { metaKey: true });
    expect(d.handle(capture, "capture")).toBe(true);
    expect(run).toHaveBeenCalledTimes(1);
    expect(capture.prevented).toBe(true);
    expect(capture.stopped).toBe(true);
  });

  it("fires modifier chords and Esc inside text fields, never character keys", () => {
    document.body.innerHTML = `<input id="notes" />`;
    const input = document.getElementById("notes")!;
    const d = createShortcutDispatcher();
    const stop = vi.fn();
    const night = vi.fn();
    const help = vi.fn();
    const esc = vi.fn(() => false as const);
    d.register({ id: "stop", keys: "Mod+.", label: "Stop", run: stop });
    d.register({ id: "night", keys: "Shift+N", label: "Night", run: night });
    d.register({ id: "help", keys: "?", label: "Help", run: help });
    d.register({ id: "esc", keys: "Escape", label: "Esc", run: esc });

    // Typing "NGC 7000 ?" into the notes field.
    for (const ch of "NGC 7000 ?") {
      const shiftKey = ch === "?" || (ch >= "A" && ch <= "Z");
      d.handle(key(ch, { shiftKey, target: input }), "capture");
      d.handle(key(ch, { shiftKey, target: input }), "bubble");
    }
    expect(night).not.toHaveBeenCalled();
    expect(help).not.toHaveBeenCalled();
    expect(d.pendingChord()).toBeNull();

    expect(d.handle(key(".", { ctrlKey: true, target: input }), "capture")).toBe(true);
    expect(stop).toHaveBeenCalledTimes(1);
    const escape = key("Escape", { target: input });
    expect(d.handle(escape, "bubble")).toBe(false);
    expect(esc).toHaveBeenCalledTimes(1);
    expect(escape.prevented).toBe(false);
  });

  it("matches Shift for letters and ignores it for punctuation", () => {
    const d = createShortcutDispatcher();
    const night = vi.fn();
    const help = vi.fn();
    d.register({ id: "night", keys: "Shift+N", label: "Night", run: night });
    d.register({ id: "help", keys: "?", label: "Help", run: help });
    expect(d.handle(key("n"), "bubble")).toBe(false);
    expect(d.handle(key("N", { shiftKey: true }), "bubble")).toBe(true);
    expect(d.handle(key("?", { shiftKey: true }), "bubble")).toBe(true);
    expect(d.handle(key("?"), "bubble")).toBe(true);
    expect(night).toHaveBeenCalledTimes(1);
    expect(help).toHaveBeenCalledTimes(2);
  });

  it("runs G chords within the timeout and drops a stale first key", () => {
    let now = 1000;
    const d = createShortcutDispatcher({ now: () => now, chordTimeoutMs: 1500 });
    const overview = vi.fn();
    const observe = vi.fn();
    d.register({ id: "go.overview", keys: "G H", label: "Overview", run: overview });
    d.register({ id: "go.observe", keys: "G O", label: "Observe", run: observe });

    expect(d.handle(key("g"), "bubble")).toBe(true);
    expect(d.pendingChord()?.key).toBe("g");
    expect(d.handle(key("o"), "bubble")).toBe(true);
    expect(observe).toHaveBeenCalledTimes(1);
    expect(d.pendingChord()).toBeNull();

    d.handle(key("g"), "bubble");
    now += 2000;
    expect(d.handle(key("h"), "bubble")).toBe(false);
    expect(overview).not.toHaveBeenCalled();

    // A modifier key between the two steps does not cancel the chord.
    d.handle(key("g"), "bubble");
    d.handle(key("Shift"), "bubble");
    d.handle(key("h"), "bubble");
    expect(overview).toHaveBeenCalledTimes(1);
  });

  it("a key that is not the chord's second step cancels it and is handled normally", () => {
    const d = createShortcutDispatcher();
    const help = vi.fn();
    d.register({ id: "go.observe", keys: "G O", label: "Observe", run: vi.fn() });
    d.register({ id: "help", keys: "?", label: "Help", run: help });
    d.handle(key("g"), "bubble");
    expect(d.handle(key("?", { shiftKey: true }), "bubble")).toBe(true);
    expect(help).toHaveBeenCalledTimes(1);
  });

  it("the character-key setting turns single keys off and leaves chords with modifiers on", () => {
    let enabled = false;
    const d = createShortcutDispatcher({ characterShortcuts: () => enabled });
    const night = vi.fn();
    const palette = vi.fn();
    d.register({ id: "night", keys: "Shift+N", label: "Night", run: night });
    d.register({ id: "palette", keys: "Mod+K", label: "Palette", run: palette });
    d.register({ id: "go", keys: "G O", label: "Observe", run: vi.fn() });
    expect(d.handle(key("N", { shiftKey: true }), "bubble")).toBe(false);
    expect(d.handle(key("g"), "bubble")).toBe(false);
    expect(d.handle(key("k", { ctrlKey: true }), "capture")).toBe(true);
    expect(palette).toHaveBeenCalledTimes(1);
    enabled = true;
    expect(d.handle(key("N", { shiftKey: true }), "bubble")).toBe(true);
    expect(night).toHaveBeenCalledTimes(1);
  });

  it("skips bubble-phase keys an element already handled", () => {
    const d = createShortcutDispatcher();
    const run = vi.fn();
    d.register({ id: "help", keys: "?", label: "Help", run });
    expect(d.handle(key("?", { defaultPrevented: true }), "bubble")).toBe(false);
    expect(run).not.toHaveBeenCalled();
  });

  it("does not repeat on a held key unless allowed", () => {
    const d = createShortcutDispatcher();
    const run = vi.fn();
    d.register({ id: "night", keys: "Shift+N", label: "Night", run });
    d.handle(key("N", { shiftKey: true }), "bubble");
    const held = key("N", { shiftKey: true, repeat: true });
    expect(d.handle(held, "bubble")).toBe(true);
    expect(held.prevented).toBe(true);
    expect(run).toHaveBeenCalledTimes(1);
  });

  it("pane-scoped bindings fire only with focus inside their element and win over global ones", () => {
    document.body.innerHTML = `<div id="pane"><button id="inside">x</button></div><button id="outside">y</button>`;
    const pane = document.getElementById("pane")!;
    const d = createShortcutDispatcher();
    const global = vi.fn();
    const scoped = vi.fn();
    d.register({ id: "global", keys: "?", label: "Help", run: global });
    const off = d.register({ id: "scoped", keys: "?", label: "Pane help", scope: () => pane, run: scoped });
    d.handle(key("?", { target: document.getElementById("inside") }), "bubble");
    d.handle(key("?", { target: document.getElementById("outside") }), "bubble");
    expect(scoped).toHaveBeenCalledTimes(1);
    expect(global).toHaveBeenCalledTimes(1);
    off();
    d.handle(key("?", { target: document.getElementById("inside") }), "bubble");
    expect(global).toHaveBeenCalledTimes(2);
  });

  it("a binding that returns false lets the key pass", () => {
    const d = createShortcutDispatcher();
    d.register({ id: "esc", keys: "Escape", label: "Esc", run: () => false });
    const event = key("Escape");
    expect(d.handle(event, "bubble")).toBe(false);
    expect(event.prevented).toBe(false);
  });

  it("attach listens in both phases on a real window", () => {
    const d = createShortcutDispatcher();
    const palette = vi.fn();
    const help = vi.fn();
    d.register({ id: "palette", keys: "Mod+K", label: "Palette", run: palette });
    d.register({ id: "help", keys: "?", label: "Help", run: help });
    const detach = d.attach(window);
    // A second window listener in the bubble phase (the shadcn SidebarProvider's Ctrl/Cmd+B) never sees a consumed chord.
    const late = vi.fn();
    window.addEventListener("keydown", late);
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true, cancelable: true }));
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "?", shiftKey: true, bubbles: true, cancelable: true }));
    expect(palette).toHaveBeenCalledTimes(1);
    expect(help).toHaveBeenCalledTimes(1);
    expect(late).toHaveBeenCalledTimes(1);
    detach();
    window.removeEventListener("keydown", late);
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "?", bubbles: true }));
    expect(help).toHaveBeenCalledTimes(1);
  });

  it("lists bindings in registration order and notifies on change", () => {
    const d = createShortcutDispatcher();
    const listener = vi.fn();
    d.subscribe(listener);
    const off = d.register({ id: "a", keys: "?", label: "A", run: vi.fn() });
    d.register({ id: "b", keys: "Mod+K", label: "B", run: vi.fn() });
    expect(d.list().map((b) => b.id)).toEqual(["a", "b"]);
    off();
    expect(d.list().map((b) => b.id)).toEqual(["b"]);
    expect(listener).toHaveBeenCalledTimes(3);
  });
});
