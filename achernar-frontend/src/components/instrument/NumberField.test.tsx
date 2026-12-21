// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { usePrefs } from "@/lib/theme/prefs";
import { NumberField } from "./NumberField";

afterEach(() => {
  cleanup();
  usePrefs.setState({ theme: "graphite" });
  vi.unstubAllGlobals();
});

function coarsePointer() {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query === "(pointer: coarse)",
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

function setup(props: Partial<Parameters<typeof NumberField>[0]> = {}) {
  const onCommit = vi.fn();
  const utils = render(
    <div>
      <NumberField label="Exposure" value={30} unit="s" min={0.001} max={600} step={1} precision={1} onCommit={onCommit} {...props} />
      <button type="button">elsewhere</button>
    </div>,
  );
  const input = screen.getByRole("spinbutton", { name: "Exposure" }) as HTMLInputElement;
  return { ...utils, input, onCommit };
}

describe("NumberField draft and commit (plan 7.2)", () => {
  it("shows the given value while clean", () => {
    const { input } = setup();
    expect(input.value).toBe("30.0");
    expect(input.getAttribute("aria-valuenow")).toBe("30");
    expect(input.getAttribute("inputmode")).toBe("decimal");
    expect(input.getAttribute("autocomplete")).toBe("off");
  });

  it("does not send while typing; commits on Enter", () => {
    const { input, onCommit } = setup();
    fireEvent.change(input, { target: { value: "45" } });
    expect(onCommit).not.toHaveBeenCalled();
    expect(input.value).toBe("45");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).toHaveBeenCalledWith(45);
  });

  it("after a commit, shows the readback, not the request", () => {
    const { input, onCommit, rerender } = setup();
    fireEvent.change(input, { target: { value: "45" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).toHaveBeenCalledWith(45);
    // No readback yet: the authoritative value is still 30.
    expect(input.value).toBe("30.0");
    // The device applied a different value.
    rerender(
      <div>
        <NumberField label="Exposure" value={30} unit="s" min={0.001} max={600} precision={1} onCommit={onCommit} hint="Applied 30 s (asked 45 s)" />
      </div>,
    );
    expect(screen.getByText("Applied 30 s (asked 45 s)")).toBeTruthy();
  });

  it("commits on blur when focus leaves the field", () => {
    const { input, onCommit } = setup();
    fireEvent.change(input, { target: { value: "12" } });
    fireEvent.blur(input, { relatedTarget: screen.getByRole("button", { name: "elsewhere" }) });
    expect(onCommit).toHaveBeenCalledWith(12);
  });

  it("keeps the draft on blur when commitOnBlur is false (hardware fields)", () => {
    const { input, onCommit } = setup({ commitOnBlur: false });
    fireEvent.change(input, { target: { value: "12" } });
    fireEvent.blur(input, { relatedTarget: screen.getByRole("button", { name: "elsewhere" }) });
    expect(onCommit).not.toHaveBeenCalled();
    expect(input.value).toBe("12");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).toHaveBeenCalledWith(12);
  });

  it("does not commit on blur when focus moves to Apply; Apply commits", () => {
    const { input, onCommit } = setup();
    fireEvent.change(input, { target: { value: "12" } });
    const apply = screen.getByRole("button", { name: "Apply" });
    fireEvent.blur(input, { relatedTarget: apply });
    expect(onCommit).not.toHaveBeenCalled();
    fireEvent.click(apply);
    expect(onCommit).toHaveBeenCalledTimes(1);
    expect(onCommit).toHaveBeenCalledWith(12);
  });

  it("Escape reverts the draft", () => {
    const { input, onCommit } = setup();
    fireEvent.change(input, { target: { value: "99" } });
    fireEvent.keyDown(input, { key: "Escape" });
    expect(input.value).toBe("30.0");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("does not resend an unchanged value", () => {
    const { input, onCommit } = setup();
    fireEvent.change(input, { target: { value: "30" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("shows a range error inline while typing and refuses to commit", () => {
    const { input, onCommit, container } = setup();
    fireEvent.change(input, { target: { value: "700" } });
    // Read textContent: Testing Library's normaliser would fold the U+202F into a space.
    const error = container.querySelector<HTMLElement>("[data-slot=number-field-error]")!;
    expect(error.textContent).toBe("Maximum is 600.0\u202Fs");
    expect(input.getAttribute("aria-invalid")).toBe("true");
    expect(input.getAttribute("aria-describedby")).toContain(error.id);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).not.toHaveBeenCalled();
    expect(input.value).toBe("700");
  });

  it("reports an unparsable draft only when a commit is tried", () => {
    const { input, onCommit } = setup();
    fireEvent.change(input, { target: { value: "-" } });
    expect(screen.queryByText("Enter a number")).toBeNull();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.getByText("Enter a number")).toBeTruthy();
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("arrow keys step the draft without sending it", () => {
    const { input, onCommit } = setup({ step: 5 });
    fireEvent.keyDown(input, { key: "ArrowUp" });
    expect(input.value).toBe("35.0");
    expect(onCommit).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).toHaveBeenCalledWith(35);
  });

  it("has step buttons for coarse pointers only, and they keep focus in the input", () => {
    const { input, onCommit } = setup();
    const up = screen.getByRole("button", { name: "Increase Exposure" });
    expect(up.className).toContain("hidden");
    expect(up.className).toContain("pointer-coarse:inline-flex");
    const down = fireEvent.pointerDown(up);
    expect(down).toBe(false); // default prevented: focus stays in the input
    fireEvent.click(up);
    expect(input.value).toBe("31.0");
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("shows — as the placeholder for an unknown value", () => {
    const { input } = setup({ value: null });
    expect(input.value).toBe("");
    expect(input.getAttribute("placeholder")).toBe("—");
    expect(input.getAttribute("aria-valuetext")).toBe("no data");
  });

  it("disables with a visible reason, without opacity", () => {
    const { input } = setup({ disabledReason: "Not supported by this camera driver" });
    expect(input.disabled).toBe(true);
    expect(screen.getByText("Not supported by this camera driver")).toBeTruthy();
    expect(input.getAttribute("aria-describedby")).toBeTruthy();
    expect(input.className).toContain("disabled:text-fg-disabled");
  });

  it("passes inputMode none for the Night keypad", () => {
    const { input } = setup({ inputMode: "none" });
    expect(input.getAttribute("inputmode")).toBe("none");
  });
});

describe("Night keypad", () => {
  it.each(["graphite", "daylight"] as const)("keeps a normal decimal field on coarse pointers in %s", (theme) => {
    coarsePointer();
    usePrefs.setState({ theme });
    const { input } = setup();
    expect(input.readOnly).toBe(false);
    expect(input.inputMode).toBe("decimal");
    fireEvent.click(input);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("keeps physical keyboard editing on a fine pointer in Night", () => {
    usePrefs.setState({ theme: "night" });
    const { input, onCommit } = setup();
    expect(input.readOnly).toBe(false);
    fireEvent.change(input, { target: { value: "32" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).toHaveBeenCalledWith(32);
  });

  it("serves range errors in-page and commits only when Apply succeeds", async () => {
    coarsePointer();
    usePrefs.setState({ theme: "night" });
    const { input, onCommit } = setup();
    expect(input.readOnly).toBe(true);
    expect(input.inputMode).toBe("none");
    fireEvent.click(input);
    const keypad = within(await screen.findByRole("dialog", { name: "Exposure" }));
    for (const key of ["7", "0", "0", "Apply"]) fireEvent.click(keypad.getByRole("button", { name: key }));
    expect(keypad.getByRole("alert").textContent).toBe("Maximum is 600.0\u202Fs");
    expect(onCommit).not.toHaveBeenCalled();
    for (const key of ["Clear", "1", "Decimal point", "5", "Apply"]) fireEvent.click(keypad.getByRole("button", { name: key }));
    expect(onCommit).toHaveBeenCalledTimes(1);
    expect(onCommit).toHaveBeenCalledWith(1.5);
    expect(screen.queryByRole("dialog", { name: "Exposure" })).toBeNull();
    expect(input.value).toBe("30.0");
  });

  it("starts with any prior field draft and cancelling only drops the keypad draft", async () => {
    coarsePointer();
    usePrefs.setState({ theme: "night" });
    const { input, onCommit } = setup({ commitOnBlur: false });
    fireEvent.keyDown(input, { key: "ArrowUp" });
    fireEvent.keyDown(input, { key: "Enter" });
    const keypad = within(await screen.findByRole("dialog", { name: "Exposure" }));
    expect(keypad.getByRole("status").textContent).toBe("31.0");
    fireEvent.click(keypad.getByRole("button", { name: "3" }));
    fireEvent.click(keypad.getByRole("button", { name: "Cancel" }));
    expect(input.value).toBe("31.0");
    expect(onCommit).not.toHaveBeenCalled();
  });
});
