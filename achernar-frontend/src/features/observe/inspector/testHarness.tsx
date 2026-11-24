/*
 * Test harness for the inspector tabs (jsdom). Test-only: never imported by
 * app code. The API module is mocked by each test file (vi.mock is per file);
 * this sets the shared stores the tabs read and renders with the providers
 * the app gives them (QueryClient, router).
 */

import { act, fireEvent, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { useFormatSelection } from "@/lib/camera/cameraSession";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { commandStore } from "@/lib/commands/lifecycle";
import { useReconnectStore } from "@/lib/commands/reconnect";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { EquipmentState } from "@/types/achernar";
import { DEFAULT_EXPOSURE_S, useCaptureSettings } from "../capture/captureSettings";
import type { LiveCamera } from "./testFixtures";

/** What `/status` shows next: fresh, unless `online` is false (no fresh status at all). */
export function setStatus(camera: LiveCamera | null, online = true): void {
  const data: EquipmentState | undefined = online ? { connected: true, camera } : undefined;
  act(() => {
    useStatusStore.setState({ data, lastGood: data, fetchedAt: Date.now(), failed: !online, loading: false, now: Date.now() });
  });
}

export function resetStores(): void {
  commandStore.setState({ records: {}, order: [], activity: [] });
  useReconnectStore.setState({ rejection: null });
  useFormatSelection.setState({ byConnection: {} });
  useSessionCaptures.setState({ captures: [] });
  useCaptureSettings.setState({ exposure: DEFAULT_EXPOSURE_S });
  try {
    sessionStorage.clear();
  } catch {
    // No storage in this environment.
  }
}

/** Radix Select and Switch reach for layout APIs jsdom lacks. */
export function stubLayoutApis(): void {
  Element.prototype.scrollIntoView ??= vi.fn();
  Element.prototype.hasPointerCapture ??= vi.fn(() => false);
  Element.prototype.releasePointerCapture ??= vi.fn();
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
}

export function renderWithProviders(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

export async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

export async function click(element: HTMLElement): Promise<void> {
  await act(async () => {
    fireEvent.click(element);
  });
  await advance(0);
}

/** Opens a Radix Select by its trigger and picks the option whose text starts with `option`. */
export async function choose(trigger: HTMLElement, option: string | RegExp): Promise<void> {
  await click(trigger);
  await click(screen.getByRole("option", { name: option }));
}

/** Types into a NumberField and commits with Enter. */
export async function enterNumber(input: HTMLElement, value: string): Promise<void> {
  await act(async () => {
    fireEvent.change(input, { target: { value } });
  });
  await act(async () => {
    fireEvent.keyDown(input, { key: "Enter" });
  });
  await advance(0);
}

export const button = (name: string | RegExp) => screen.getByRole("button", { name });
