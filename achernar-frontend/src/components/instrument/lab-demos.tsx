/*
 * Stateful demo components for the /__lab fixtures (redesign plan D15, M2).
 * Local timers only, no network. Lab only.
 */

import { lazy, useEffect, useRef, useState, type ReactNode } from "react";
import { commandStore } from "@/lib/commands/lifecycle";
import { actionRegistry } from "@/lib/commands/registry";
import { createRunner } from "@/lib/commands/runner";
import { formatExposure } from "@/lib/format";
import type { RelayCommandResult } from "@/types/achernar";
import { PaneBoundary } from "./Boundary";
import { CommandButton } from "./CommandButton";
import { liveFixtureSource } from "./lab-data";
import { NumberField } from "./NumberField";
import { TimeSeries } from "./TimeSeries";

export function LiveChart() {
  const [source] = useState(liveFixtureSource);
  return <TimeSeries source={source} series={[{ id: "hfr", label: "HFR (20 Hz fixture feed)", slot: 1, unit: "px" }]} label="HFR, fixture feed at 20 Hz, last 60 s" windowSeconds={60} />;
}

/* Readback simulation: the "camera" clamps exposure to 30 s and answers after 600 ms. */
export function ExposureFieldDemo() {
  const [value, setValue] = useState<number | null>(2);
  const [asked, setAsked] = useState<number | null>(null);
  const [applied, setApplied] = useState<{ asked: number; got: number } | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);
  const onCommit = (next: number) => {
    setAsked(next);
    setApplied(null);
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      const got = Math.min(30, next);
      setValue(got);
      setAsked(null);
      setApplied(got === next ? null : { asked: next, got });
    }, 600);
  };
  const hint = asked !== null
    ? `Requested ${formatExposure(asked)}…`
    : applied
      ? `Applied ${formatExposure(applied.got)} (asked ${formatExposure(applied.asked)})`
      : undefined;
  return <NumberField label="Exposure" value={value} unit="s" min={0.001} max={600} step={1} precision={3} onCommit={onCommit} hint={hint} />;
}

export function GainFieldDemo() {
  const [value, setValue] = useState<number | null>(800);
  return <NumberField label="ISO" value={value} min={100} max={51200} step={100} precision={0} onCommit={setValue} />;
}

export function Thrower({ armed = true }: { armed?: boolean }): ReactNode {
  if (armed) throw new Error("Fixture: the viewer threw while drawing a frame");
  return <p className="p-3 text-sm text-fg">Recovered after reload (fixture).</p>;
}

/* Throws until the boundary has reported the error once, so Reload pane recovers. */
export function RecoveringBoundary() {
  const [armed, setArmed] = useState(true);
  return (
    <PaneBoundary name="Viewer" onError={() => setArmed(false)}>
      <Thrower armed={armed} />
    </PaneBoundary>
  );
}

export const NeverLoads = lazy(() => new Promise<never>(() => {}));

/*
 * CommandButton demos. A Lab-only runner on the app's command store (so the
 * button sees its records) with a fixed direct transport, no status and a
 * fake send per demo: nothing leaves the page.
 */
const labRunner = createRunner({
  store: commandStore,
  registry: actionRegistry,
  transport: () => "direct",
  send: () => Promise.reject(new Error("Lab: every demo supplies its own send.")),
  sendDirect: () => Promise.reject(new Error("Lab: no direct route.")),
  status: () => null,
  subscribeStatus: () => () => {},
  refetch: () => {},
  now: () => Date.now(),
});

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

type LabBehaviour = "answers" | "refuses" | "no-reply";

const LAB_SEND: Readonly<Record<LabBehaviour, () => Promise<RelayCommandResult>>> = {
  answers: async () => {
    await wait(1500);
    return { ok: true, payload: { cameras: [] } };
  },
  refuses: async () => {
    await wait(800);
    throw Object.assign(new Error("HTTP 409"), {
      status: 409,
      bodyText: JSON.stringify({ error: { code: "camera_busy", message: "camera is busy with a capture (fixture)" } }),
    });
  },
  "no-reply": async () => {
    await wait(800);
    throw new TypeError("Failed to fetch (fixture)");
  },
};

/* Distinct targets, so the demos do not block one another. */
const LAB_TARGET: Readonly<Record<LabBehaviour, string>> = { answers: "camera", refuses: "mount", "no-reply": "focuser" };

export function LabCommandButton({ behaviour, label }: { behaviour: LabBehaviour; label: string }) {
  const payload = { equipment_type: LAB_TARGET[behaviour] };
  return (
    <CommandButton
      action="equipment.discover"
      label={label}
      payload={payload}
      run={(confirmed) => labRunner.run("equipment.discover", { payload, confirmed, subject: "fixture command", send: LAB_SEND[behaviour] })}
    />
  );
}
