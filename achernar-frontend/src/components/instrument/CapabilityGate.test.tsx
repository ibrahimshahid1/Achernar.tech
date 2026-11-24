// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { Button } from "@/components/ui/button";
import { CapabilityGate } from "./CapabilityGate";

afterEach(cleanup);

describe("CapabilityGate", () => {
  it("renders the control untouched while the capability holds", () => {
    render(<CapabilityGate requires={{ ok: true }}><Button>Capture</Button></CapabilityGate>);
    const button = screen.getByRole("button", { name: "Capture" });
    expect(button).toHaveProperty("disabled", false);
    expect(document.querySelector('[data-slot="disabled-reason"]')).toBeNull();
  });

  it("disables the control and writes the reason under it, linked for assistive tech", () => {
    render(<CapabilityGate requires={() => ({ ok: false, reason: "No daemon link" })}><Button>Capture</Button></CapabilityGate>);
    const button = screen.getByRole("button", { name: "Capture" });
    expect(button).toHaveProperty("disabled", true);
    const reason = screen.getByText("No daemon link");
    expect(button.getAttribute("aria-describedby")).toContain(reason.id);
    // Visible text, never a tooltip.
    expect(document.querySelector("[title]")).toBeNull();
  });

  it("keeps an existing aria-describedby", () => {
    render(
      <CapabilityGate requires={{ ok: false, reason: "Camera busy: exposure in progress" }}>
        <Button aria-describedby="hint">Re-read</Button>
      </CapabilityGate>,
    );
    expect(screen.getByRole("button").getAttribute("aria-describedby")).toMatch(/^hint /);
  });

  it("hides the control in hide mode", () => {
    const { container } = render(
      <CapabilityGate mode="hide" requires={{ ok: false, reason: "Not configured" }}><Button>Park</Button></CapabilityGate>,
    );
    expect(container.innerHTML).toBe("");
  });

  it("passes the state to a render function", () => {
    render(
      <CapabilityGate requires={{ ok: false, reason: "Stop live view to change format" }}>
        {({ disabled, reasonId }) => <button type="button" disabled={disabled} aria-describedby={reasonId}>Format</button>}
      </CapabilityGate>,
    );
    const button = screen.getByRole("button", { name: "Format" });
    expect(button).toHaveProperty("disabled", true);
    expect(document.getElementById(button.getAttribute("aria-describedby")!)?.textContent).toBe("Stop live view to change format");
  });
});
