/*
 * The status bar (plan 5.5): 24 px (32 on coarse pointers) on `bg` with a
 * top hairline, shown at 840 px and wider and hidden in compact height.
 *
 * [Link live · 0.4 s · Direct] [Camera · Live view] [Focuser · idle]
 * (configured devices only) [Measurements 0.8 s] … [Exposing · est. 42 of
 * 120 s] … [UTC 03:42:10] [Local 23:42:10] [Night 40%]
 *
 * On fine pointers every item opens a Radix Popover with details. On coarse
 * pointers the items are not interactive (32 px cannot meet the 44 px target
 * rule); the same details are in the header link chip and on Overview.
 * The live regions are not here: they live in the shell (phones hide this bar).
 */

import { useSyncExternalStore, type ReactNode } from "react";
import { useShallow } from "zustand/react/shallow";
import { KeyValueList, StatusChip } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { DEVICE_NOUN } from "@/lib/commands/daemonErrors";
import { useCommandStore } from "@/lib/commands/lifecycle";
import { formatAgo, NO_DATA } from "@/lib/format";
import type { StatusView } from "@/lib/status/statusView";
import { daemonSocket, socketFresh } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useVisionFeedStore } from "@/lib/telemetry/visionObservation";
import { usePrefs } from "@/lib/theme/prefs";
import { cn } from "@/lib/utils";
import { useSessionFacts } from "./alertFeed";
import { LinkDetails } from "./LinkChip";
import { useCoarsePointer } from "./usePointer";
import { captureProgressLabel, configuredDevices, deviceView, measurementView } from "./statusViews";
import { measurementsSocketUrl } from "./useAlertFeed";
import { useLinkView, useRigTransport } from "./useShellStatus";

const ITEM = "inline-flex h-full shrink-0 items-center gap-1 px-1.5 text-sm whitespace-nowrap";

/**
 * One item. Its visible text is its accessible name (WCAG 2.5.3, label in
 * name): "Link live · 0.4 s · Direct" is what a speech user says to press it.
 */
function StatusItem({ children, details }: { children: ReactNode; details: ReactNode }) {
  const coarse = useCoarsePointer();
  if (coarse) {
    return <span data-slot="status-item" className={ITEM}>{children}</span>;
  }
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button type="button" data-slot="status-item" className={cn(ITEM, "rounded-sm hover:bg-surface-2", FOCUS_RING)}>
          {children}
        </button>
      </PopoverTrigger>
      <PopoverContent side="top" align="start" className="w-80">
        {details}
      </PopoverContent>
    </Popover>
  );
}

function Chip({ view, prefix, now }: { view: StatusView; prefix?: string; now?: number }) {
  return (
    <>
      {prefix ? <span className="text-fg-secondary">{prefix}</span> : null}
      <StatusChip {...view} now={now} size="sm" className="pointer-events-none" />
    </>
  );
}

function LinkItem() {
  const view = useLinkView();
  const transport = useRigTransport();
  return (
    <StatusItem details={<LinkDetails />}>
      <Chip view={view} />
      <span className="text-fg-tertiary">{`· ${transport}`}</span>
    </StatusItem>
  );
}

function DeviceItems() {
  const facts = useSessionFacts((s) => s.facts);
  const data = useStatusStore((s) => s.data);
  const now = useStatusStore((s) => s.now);
  return (
    <>
      {configuredDevices(facts).map((kind) => {
        const view = deviceView(kind, data, facts);
        const noun = DEVICE_NOUN[kind];
        return (
          <StatusItem
            key={kind}
            details={
              <div className="flex flex-col gap-2">
                <StatusChip {...view} now={now} size="md" />
                <p className="text-sm text-fg-tertiary">
                  {data ? `${noun} as the daemon reports it now.` : "No current status: the device state is unknown."}
                </p>
              </div>
            }
          >
            <Chip view={view} prefix={noun} now={now} />
          </StatusItem>
        );
      })}
    </>
  );
}

function useSocketSnapshot() {
  return useSyncExternalStore(daemonSocket.onSnapshot, daemonSocket.getSnapshot, daemonSocket.getSnapshot);
}

function MeasurementItem() {
  const url = measurementsSocketUrl();
  const now = useStatusStore((s) => s.now);
  const snapshot = useSocketSnapshot();
  const { latest, receivedAt } = useVisionFeedStore(useShallow((s) => ({ latest: s.latest, receivedAt: s.receivedAt })));
  const view = measurementView({ url, socketFresh: socketFresh(snapshot, now), latest, receivedAt, now });
  return (
    <StatusItem
      details={
        <KeyValueList
          dense
          aria-label="Measurement details"
          rows={[
            { id: "path", key: "Path", value: url === null ? "Not reachable over the relay" : "Telemetry socket, direct" },
            { id: "socket", key: "Socket", value: url === null ? NO_DATA : snapshot.phase },
            { id: "last", key: "Last observation", value: receivedAt === null ? NO_DATA : formatAgo(now - receivedAt) },
            { id: "status", key: "Status", value: latest?.status ?? NO_DATA },
          ]}
        />
      }
    >
      <Chip view={view} />
    </StatusItem>
  );
}

function ExposureItem() {
  const label = useCommandStore((s) => captureProgressLabel(s.records, s.order));
  const exposing = useStatusStore((s) => (s.data?.camera?.status === "exposing" ? s.data.camera.progress ?? null : undefined));
  if (!label && exposing === undefined) return null;
  const text = label ?? (typeof exposing === "number" ? `Exposing · est. ${Math.round(exposing * 100)}%` : "Exposing");
  return (
    <span data-slot="status-item" className={ITEM}>
      <StatusChip level="active" label={text} size="sm" />
    </span>
  );
}

const pad = (n: number) => String(n).padStart(2, "0");

function Clocks() {
  const now = useStatusStore((s) => s.now);
  const showUtc = usePrefs((s) => s.timeFormat === "both");
  const d = new Date(now);
  const utc = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
  const local = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  return (
    <>
      {showUtc ? <span data-slot="status-item" className={cn(ITEM, "font-mono text-fg-secondary")}>
        <span className="font-sans">UTC</span> {utc}
      </span> : null}
      <span data-slot="status-item" className={cn(ITEM, "font-mono text-fg-secondary")}>
        <span className="font-sans">Local</span> {local}
      </span>
    </>
  );
}

function NightLevel() {
  const { night, level } = usePrefs(useShallow((s) => ({ night: s.theme === "night", level: s.nightLevel })));
  if (!night) return null;
  return <span data-slot="status-item" className={cn(ITEM, "text-fg-secondary")}>{`Night ${Math.round(level * 100)}%`}</span>;
}

export function StatusBar() {
  return (
    <footer
      data-slot="status-bar"
      aria-label="Status"
      className="flex h-6 shrink-0 items-stretch overflow-hidden border-t border-border bg-background text-fg pointer-coarse:h-8"
    >
      <div className="flex min-w-0 flex-1 items-stretch overflow-hidden">
        <LinkItem />
        <DeviceItems />
        <MeasurementItem />
        <ExposureItem />
      </div>
      <div className="flex shrink-0 items-stretch">
        <Clocks />
        <NightLevel />
      </div>
    </footer>
  );
}
