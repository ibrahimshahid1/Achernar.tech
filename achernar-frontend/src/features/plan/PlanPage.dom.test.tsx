// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { usePrefs } from "@/lib/theme/prefs";
import PlanPage from "./PlanPage";
import { SiteSettings } from "./SiteSettings";
import { OBSERVING_SITE_KEY, useObservingSite } from "./observingSite";

const SITE = { latitude: 36.073, longitude: -79.792, elevation: 250 };

beforeEach(() => {
  localStorage.clear();
  useObservingSite.setState({ site: null });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("Tonight workspace", () => {
  it("links to manual site settings before there is a saved position", () => {
    render(<MemoryRouter><PlanPage /></MemoryRouter>);
    expect(screen.getByRole("link", { name: "Open site settings" }).getAttribute("href")).toBe("/settings#site");
    expect(screen.getByText("Planned — Sequencer. Requires a daemon sequence API.")).toBeTruthy();
    expect(screen.queryByRole("img", { name: /Tonight altitude chart/ })).toBeNull();
  });

  it("renders a saved site's chart and updates the target from decimal J2000 coordinates", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-21T23:30:00Z"));
    useObservingSite.setState({ site: SITE });
    const { container } = render(<MemoryRouter><PlanPage /></MemoryRouter>);
    expect(container.querySelector("[data-time-axis=local]")).toBeTruthy();
    expect(container.querySelector("[data-time-axis=utc]")).toBeTruthy();
    expect(container.querySelector("[data-curve=moon]")).toBeTruthy();
    expect(container.querySelector("[data-now]")).toBeTruthy();
    expect(container.querySelector("select")).toBeNull();
    fireEvent.change(screen.getByLabelText("Right ascension (h)"), { target: { value: "5.5881" } });
    fireEvent.change(screen.getByLabelText("Declination (°)"), { target: { value: "-5.3911" } });
    fireEvent.click(screen.getByRole("button", { name: "Plot target" }));
    expect(screen.getByRole("img", { name: "Tonight altitude chart, Moon and Custom target" })).toBeTruthy();
    expect(container.querySelector("[data-curve=target]")).toBeTruthy();
  });

  it.each([
    ["daylight", "graphite"],
    ["night", "night"],
  ])("uses a %s workspace with a %s plot well", (theme, wellTheme) => {
    document.documentElement.dataset.theme = theme;
    useObservingSite.setState({ site: SITE });
    try {
      const { container } = render(<MemoryRouter><PlanPage /></MemoryRouter>);
      expect(container.querySelector("[data-slot=tonight-chart]")?.getAttribute("data-theme")).toBe(wellTheme);
    } finally {
      delete document.documentElement.dataset.theme;
    }
  });
});

describe("Observing site settings", () => {
  it("validates manual settings, persists them on Save, and clears them on Remove", () => {
    render(<MemoryRouter><SiteSettings /></MemoryRouter>);
    fireEvent.change(screen.getByLabelText("Latitude (°)"), { target: { value: "-91" } });
    fireEvent.click(screen.getByRole("button", { name: "Save site" }));
    expect(screen.getByLabelText("Latitude (°)").getAttribute("aria-invalid")).toBe("true");
    expect(localStorage.getItem(OBSERVING_SITE_KEY)).toBeNull();

    fireEvent.change(screen.getByLabelText("Latitude (°)"), { target: { value: String(SITE.latitude) } });
    fireEvent.change(screen.getByLabelText("Longitude (°)"), { target: { value: String(SITE.longitude) } });
    fireEvent.change(screen.getByLabelText("Elevation (m)"), { target: { value: String(SITE.elevation) } });
    fireEvent.click(screen.getByRole("button", { name: "Save site" }));
    expect(useObservingSite.getState().site).toEqual(SITE);
    expect(JSON.parse(localStorage.getItem(OBSERVING_SITE_KEY) ?? "null")).toEqual(SITE);
    fireEvent.click(screen.getByRole("button", { name: "Remove site" }));
    expect(useObservingSite.getState().site).toBeNull();
    expect(localStorage.getItem(OBSERVING_SITE_KEY)).toBeNull();
  });

  it.each([
    { theme: "night", secure: true },
    { theme: "daylight", secure: false },
  ] as const)("keeps the browser location prompt unavailable with %j", ({ theme, secure }) => {
    const previousTheme = usePrefs.getState().theme;
    const descriptor = Object.getOwnPropertyDescriptor(navigator, "geolocation");
    const getCurrentPosition = vi.fn();
    Object.defineProperty(navigator, "geolocation", { value: { getCurrentPosition }, configurable: true });
    vi.stubGlobal("isSecureContext", secure);
    usePrefs.setState({ theme });
    try {
      render(<MemoryRouter><SiteSettings /></MemoryRouter>);
      expect(screen.queryByRole("button", { name: "Use this device’s location" })).toBeNull();
      expect(getCurrentPosition).not.toHaveBeenCalled();
    } finally {
      cleanup();
      usePrefs.setState({ theme: previousTheme });
      if (descriptor) Object.defineProperty(navigator, "geolocation", descriptor);
      else Reflect.deleteProperty(navigator, "geolocation");
    }
  });
});
