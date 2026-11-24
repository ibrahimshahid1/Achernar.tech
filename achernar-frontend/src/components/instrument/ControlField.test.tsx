// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import type { CamParam } from "@/api/achernar";
import { createRecord, reduce } from "@/lib/commands/lifecycle";
import { ControlField } from "./ControlField";
import { controlPrecision, controlValueText } from "./controlFieldModel";

beforeAll(() => {
  Element.prototype.scrollIntoView ??= vi.fn();
  Element.prototype.hasPointerCapture ??= vi.fn(() => false);
  Element.prototype.releasePointerCapture ??= vi.fn();
});

afterEach(cleanup);

function param(overrides: Partial<CamParam> & Pick<CamParam, "name">): CamParam {
  return { kind: "number", read_only: false, min: 0, max: 1000, step: 1, default: 0, current: 0, choices: [], ...overrides };
}

const plain = (text: string | null | undefined) => (text ?? "").replace(/[\u00A0\u202F]/g, " ");

describe("ControlField", () => {
  it("edits a number with an explicit Apply, and Enter applies too", () => {
    const onCommit = vi.fn();
    render(<ControlField param={param({ name: "gain", current: 100, max: 500 })} onCommit={onCommit} />);
    const input = screen.getByLabelText<HTMLInputElement>("Gain");
    fireEvent.change(input, { target: { value: "250" } });
    expect(onCommit).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    expect(onCommit).toHaveBeenCalledWith(250);
    fireEvent.change(input, { target: { value: "300" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onCommit).toHaveBeenLastCalledWith(300);
  });

  it("never sends a camera command when focus simply leaves the field", () => {
    const onCommit = vi.fn();
    render(<><ControlField param={param({ name: "gain", current: 100, max: 500 })} onCommit={onCommit} /><button type="button">elsewhere</button></>);
    const input = screen.getByLabelText<HTMLInputElement>("Gain");
    fireEvent.change(input, { target: { value: "250" } });
    fireEvent.blur(input, { relatedTarget: screen.getByRole("button", { name: "elsewhere" }) });
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("shows the camera's value after a commit, never the request", () => {
    const gain = param({ name: "gain", current: 100, max: 500 });
    const { rerender } = render(<ControlField param={gain} onCommit={() => {}} />);
    const input = screen.getByLabelText<HTMLInputElement>("Gain");
    fireEvent.change(input, { target: { value: "250" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    // The write was refused and the re-read still says 100.
    rerender(<ControlField param={{ ...gain }} onCommit={() => {}} />);
    expect(input.value).toBe("100");
  });

  it("refuses an out-of-range value inline", () => {
    const onCommit = vi.fn();
    render(<ControlField param={param({ name: "gain", current: 100, max: 500 })} onCommit={onCommit} />);
    fireEvent.change(screen.getByLabelText("Gain"), { target: { value: "900" } });
    expect(screen.getByText("Maximum is 500")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("switches a bool, showing the readback state in words", () => {
    const onCommit = vi.fn();
    render(<ControlField param={param({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 0 })} onCommit={onCommit} />);
    const toggle = screen.getByRole("switch", { name: "Cooler" });
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(screen.getByText("off")).not.toBeNull();
    fireEvent.click(toggle);
    expect(onCommit).toHaveBeenCalledWith(1);
  });

  it("selects by label and submits the index, with unknown values not choosable", async () => {
    const onCommit = vi.fn();
    render(
      <ControlField
        param={param({ name: "shutter", label: "Shutter", kind: "selection", choices: ["1/125", "1/60", "Unknown value 0x0042", "1/30"], current: 1 })}
        onCommit={onCommit}
      />,
    );
    const trigger = screen.getByRole("combobox", { name: "Shutter" });
    expect(trigger.textContent).toBe("1/60");
    await act(async () => {
      fireEvent.click(trigger);
    });
    expect(screen.getByRole("option", { name: "Unknown value 0x0042" }).getAttribute("aria-disabled")).toBe("true");
    await act(async () => {
      fireEvent.click(screen.getByRole("option", { name: "1/30" }));
    });
    expect(onCommit).toHaveBeenCalledWith(3);
  });

  it("shows a read-only control as its value with a tag, and no editor", () => {
    render(<ControlField param={param({ name: "temperature", label: "Sensor temperature", kind: "celsius", unit: "°C", read_only: true, step: 0.1, current: -9.8 })} onCommit={() => {}} />);
    const field = document.querySelector('[data-slot="control-field"]')!;
    expect(plain(field.textContent)).toBe("Sensor temperature−9.8 °Cread-only");
    expect(screen.queryByRole("spinbutton")).toBeNull();
  });

  it("is disabled with a visible reason", () => {
    render(<ControlField param={param({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1 })} onCommit={() => {}} disabledReason="Camera busy: exposure in progress" />);
    const toggle = screen.getByRole("switch", { name: "Cooler" });
    expect(toggle).toHaveProperty("disabled", true);
    expect(screen.getByText("Camera busy: exposure in progress").id).toBe(toggle.getAttribute("aria-describedby"));
  });

  it("shows the write's lifecycle under the field", () => {
    const at = Date.now();
    let record = reduce(createRecord({ id: "cmd-1", action: "camera.set_parameter", target: "camera:gain", subject: "Gain 250", at }), { type: "request", at });
    record = reduce(record, { type: "outcome", at, classification: { state: "accepted", payload: {} } });
    record = reduce(record, { type: "verdict", at, verdict: { kind: "applied-differently", label: "Applied 248 (asked 250)" } });
    render(<ControlField param={param({ name: "gain", current: 248 })} onCommit={() => {}} record={record} />);
    expect(plain(document.querySelector('[data-slot="command-status"]')?.textContent)).toBe("Applied 248 (asked 250)");
  });
});

describe("controlFieldModel", () => {
  it("words values as the verifier does", () => {
    expect(controlValueText(param({ name: "iso", kind: "selection", choices: ["Auto", "100"] }), 1)).toBe("100");
    expect(controlValueText(param({ name: "cooler", kind: "bool" }), 1)).toBe("on");
    expect(plain(controlValueText(param({ name: "exposure", kind: "msec", step: 0.5 }), 12.5))).toBe("12.5 ms");
    expect(controlPrecision(0.25)).toBe(1);
    expect(controlPrecision(0.01)).toBe(2);
    expect(controlPrecision(1)).toBe(0);
  });
});
