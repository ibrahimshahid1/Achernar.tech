/*
 * The Observe inspector's Capture tab (redesign plan 6.1.5, 6.1.10, 6.1.12, S4).
 *
 * - Exposure in seconds. Gain is sent only when the camera has a numeric
 *   `gain` control, so a DSLR's ISO is never overwritten.
 * - Capture: a CommandButton routed through captureCameraBundle (unchanged)
 *   by capture/captureCommand.ts, with "RAW + JPEG + FITS bundle" when the
 *   body takes dedicated stills. The retention note is kept verbatim.
 * - While exposing: the hatched estimate "Exposing · est. 42 of 120 s · ends
 *   ≈ 23:44:10 (estimate)" from `/status` `camera.progress` (a wall-clock
 *   estimate). Abort exposure is enabled for an open bulb shutter. Stop live
 *   view disabled with its reason.
 * - Result: the latest capture of this browser session, then the session's
 *   list (up to 50). The rig's archive is not browsable from here yet.
 * - Sequences: planned.
 */

import { useId, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { CaptureResult } from "@/api/achernar";
import { CommandButton } from "@/components/instrument/CommandButton";
import { KeyValueList } from "@/components/instrument/KeyValueList";
import { NoData } from "@/components/instrument/NoData";
import { NumberField } from "@/components/instrument/NumberField";
import { Pane } from "@/components/instrument/Pane";
import { PlannedNotice } from "@/components/instrument/PlannedNotice";
import { StatusChip } from "@/components/instrument/StatusChip";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { stopLiveView, useCameraDescriptor, useSelectedFormat, type CameraSession } from "@/lib/camera/cameraSession";
import { canAbortExposure, canCapture, canStopLiveView, type CapabilityContext } from "@/lib/capabilities";
import { useSessionCaptures, type SessionCapture } from "@/lib/captures/sessionCaptures";
import { captureProgress } from "@/lib/commands/verify";
import { epochMs } from "@/lib/status/statusView";
import { formatExposure, formatNumber, formatTimestamp, MIDDOT } from "@/lib/format";
import { useNow } from "@/lib/telemetry/statusStore";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { captureGain, capturePayload, runCapture } from "../capture/captureCommand";
import { captureRetentionSummary } from "../capture/captureRetention";
import { useCaptureSettings } from "../capture/captureSettings";
import { CameraGate } from "./CameraGate";
import { formatOptionLabel } from "./cameraTabModel";
import {
  appliedExposure,
  assetRole,
  DEDICATED_STILL_SECONDARY,
  exposingLine,
  exposureComparison,
  formatBytes,
  frameSize,
  NO_SESSION_CAPTURES,
  RETENTION_NOTE,
  RETENTION_POLICY_NAME,
  SESSION_FOOTNOTE,
  shortSha,
  shutterNote,
  temperatureText,
  clockTime,
} from "./captureModel";
import { PlateSolve } from "./PlateSolve";
import { CopyValue } from "./CopyValue";
import { useInFlightCommand } from "./useLatestCommand";

export function CaptureTab() {
  const session = useCameraDescriptor();
  const ctx = useCapabilityContext({ camera: session.descriptor });
  const [shownAt] = useState(() => Date.now());
  return (
    <div data-slot="capture-tab" className="@container flex h-full min-h-0 min-w-0 flex-col overflow-y-auto bg-surface-1 text-fg">
      <CameraGate ctx={ctx} since={shownAt}>
        <CaptureSection key={ctx.camera?.connectionId ?? "?"} ctx={ctx} session={session} />
      </CameraGate>
      <LatestResult />
      <SessionList />
      <div className="shrink-0 px-2 py-2">
        <PlannedNotice feature="Sequences" requires="a daemon sequence API" />
      </div>
    </div>
  );
}

// ── Capture ──────────────────────────────────────────────────────────────

function CaptureSection({ ctx, session }: { ctx: CapabilityContext; session: CameraSession }) {
  const client = useQueryClient();
  const descriptor = session.descriptor;
  const selected = useSelectedFormat(descriptor);
  const exposure = useCaptureSettings((s) => s.exposure);
  const setExposure = useCaptureSettings((s) => s.setExposure);
  const [since] = useState(() => Date.now());
  const gain = captureGain(descriptor?.controls);
  const dedicated = descriptor?.capabilities.supports_dedicated_still === true;
  const shutter = dedicated && descriptor?.controls.find((control) => control.name === "shutter" && !control.read_only);
  const driverId = ctx.status?.camera?.driver_id ?? descriptor?.driver_id ?? null;

  return (
    <Pane title="Capture" headingLevel={3} className="shrink-0">
      <div className="flex flex-col gap-2 px-2 py-2">
        <NumberField
          label="Exposure"
          value={exposure}
          unit="s"
          min={0.001}
          step={0.1}
          precision={3}
          showApply={false}
          onCommit={setExposure}
        />
        {shutter ? (
          <p className="text-sm text-fg-secondary">
            {shutterNote(shutter.choices ?? [], exposure, descriptor?.capabilities.supports_exposure_abort === true)}
          </p>
        ) : null}
        {descriptor && !dedicated ? (
          <p className="text-sm text-fg-secondary">
            {selected.format ? `From the live-view stream: ${formatOptionLabel(selected.format, driverId)}` : "No stream format selected"}
          </p>
        ) : null}
        <CommandButton
          action="camera.capture"
          label="Capture"
          variant="default"
          secondary={dedicated ? DEDICATED_STILL_SECONDARY : undefined}
          payload={capturePayload(exposure, gain)}
          capability={canCapture(ctx, selected.format)}
          run={(confirmed) => runCapture({
            client, descriptor, format: selected.format, exposure, gain, confirmed,
            recoverable: ctx.commands?.has("camera.capture_result") ?? ctx.status?.camera?.capture_actions?.includes("camera.capture_result"),
          })}
          statusSince={since}
        />
        <p role="note" aria-label="Capture retention policy" className="text-sm text-fg-secondary">
          <strong className="font-semibold text-fg">{RETENTION_POLICY_NAME}</strong>.{RETENTION_NOTE}
        </p>
      </div>
      {ctx.camera?.exposing ? <Exposing ctx={ctx} /> : null}
    </Pane>
  );
}

function Exposing({ ctx }: { ctx: CapabilityContext }) {
  const client = useQueryClient();
  const now = useNow();
  const capture = useInFlightCommand("camera.capture", "camera");
  const camera = ctx.status?.camera;
  const asked = typeof capture?.payload.exposure === "number" ? capture.payload.exposure : null;
  const total = camera?.exposure_s ?? asked;
  const progress = captureProgress(ctx.status ?? null, total);
  const fraction = progress?.fraction ?? null;
  const remainingMs = fraction !== null && total !== null ? Math.max(0, (1 - Math.min(1, fraction)) * total * 1000) : null;
  const line = exposingLine(progress?.label ?? "Exposing", remainingMs !== null ? now + remainingMs : null);

  return (
    <section aria-label="Exposure in progress" className="flex flex-col gap-2 border-t border-border-subtle px-2 py-2">
      <div className="flex flex-col gap-1">
        <StatusChip level="active" label={line} />
        <HatchedBar fraction={fraction} label={line} />
      </div>
      <CommandButton
        action="camera.abort_exposure"
        payload={camera?.operation_id ? { capture_id: camera.operation_id } : {}}
        label="Abort exposure"
        capability={canAbortExposure(ctx, remainingMs)}
        showStatus={false}
      />
      <CommandButton
        action="camera.stop_stream"
        label="Stop live view"
        capability={canStopLiveView(ctx)}
        run={(confirmed) => stopLiveView(client, ctx.camera?.connectionId ?? null, { confirmed })}
        showStatus={false}
      />
    </section>
  );
}

/** An estimate's progress: hatched, never a solid "measured" fill (plan 4.8). */
function HatchedBar({ fraction, label }: { fraction: number | null; label: string }) {
  const patternId = `hatch-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const shown = fraction === null ? 0 : Math.min(1, Math.max(0, fraction));
  return (
    <div
      role="progressbar"
      aria-label="Exposure, estimated progress"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={fraction === null ? undefined : Math.round(shown * 100)}
      aria-valuetext={label}
      data-slot="exposure-progress"
      className="h-1.5 w-full bg-surface-3 text-status-active"
    >
      <svg width="100%" height="100%" aria-hidden="true" focusable="false" className="block">
        <defs>
          <pattern id={patternId} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="2" height="4" fill="currentColor" />
          </pattern>
        </defs>
        <rect width={`${shown * 100}%`} height="100%" fill={`url(#${patternId})`} />
      </svg>
    </div>
  );
}

// ── Result ───────────────────────────────────────────────────────────────

function LatestResult() {
  const latest = useSessionCaptures((s) => s.captures[0] ?? null);
  if (!latest) return null;
  return (
    <Pane title="Result" headingLevel={3} className="shrink-0">
      <CaptureResultView result={latest.result} />
      <PlateSolve key={latest.id} allowRequest />
    </Pane>
  );
}

function CaptureResultView({ result }: { result: CaptureResult }) {
  const meta = result.metadata;
  const warnings = meta.warnings ?? [];
  const started = epochMs(meta.timestamp);
  return (
    <div className="flex flex-col">
      <KeyValueList
        aria-label="Latest capture"
        dense
        rows={[
          { id: "size", key: "Size", value: <span className="font-mono tabular-nums">{frameSize(result)}</span> },
          { id: "exposure", key: "Exposure", value: exposureComparison(meta) },
          { id: "iso", key: "ISO", value: typeof meta.iso === "number" ? formatNumber(meta.iso) : <NoData /> },
          { id: "shutter", key: "Shutter", value: meta.shutter ? formatExposure(meta.shutter) : <NoData /> },
          { id: "temperature", key: "Temperature", value: temperatureText(meta) },
          { id: "started", key: "Started", value: started === null ? <NoData /> : formatTimestamp(started) },
          { id: "dir", key: "Saved in", value: <span className="break-all font-mono text-xs">{result.relative_dir}</span> },
        ]}
      />
      {result.assets.length > 0 ? <AssetsTable result={result} /> : null}
      <p role="status" aria-label="Capture retention outcome" className="border-t border-border-subtle px-2 py-1 text-sm text-fg-secondary">
        {captureRetentionSummary(result.retention)}
      </p>
      {warnings.length > 0 ? (
        <ul aria-label="Capture warnings" className="flex flex-col border-t border-border-subtle">
          {warnings.map((warning, i) => (
            <li key={`${i}-${warning.slice(0, 24)}`} className="border-b border-border-subtle px-2 py-1 last:border-b-0">
              <StatusChip level="caution" label={warning} />
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function AssetsTable({ result }: { result: CaptureResult }) {
  return (
    <Table aria-label="Capture assets" className="border-t border-border-subtle">
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead>Role</TableHead>
          <TableHead>Type</TableHead>
          <TableHead className="text-right">Size</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {result.assets.flatMap((asset) => [
          <TableRow key={`${asset.relative_path}-row`} className="border-b-0 hover:bg-transparent">
            <TableCell>{assetRole(asset.role)}</TableCell>
            <TableCell className="whitespace-normal break-all font-mono text-xs">{asset.media_type}</TableCell>
            <TableCell className="text-right font-mono tabular-nums">{formatBytes(asset.byte_length)}</TableCell>
          </TableRow>,
          <TableRow key={`${asset.relative_path}-detail`} className="hover:bg-transparent">
            <TableCell colSpan={3} className="h-auto whitespace-normal pt-0">
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className="flex min-w-0 flex-wrap items-center gap-1 text-xs text-fg-secondary">
                  sha256
                  <CopyValue label={`sha256 of ${assetRole(asset.role)}`} value={asset.sha256} short={shortSha(asset.sha256)} className="min-w-0 flex-1" />
                </span>
                <span className="break-all font-mono text-xs text-fg-tertiary">{asset.relative_path}</span>
              </span>
            </TableCell>
          </TableRow>,
        ])}
      </TableBody>
    </Table>
  );
}

// ── This browser session ─────────────────────────────────────────────────

function SessionList() {
  const captures = useSessionCaptures((s) => s.captures);
  return (
    <Pane title="Captures from this browser session" headingLevel={3} className="shrink-0">
      {captures.length === 0 ? (
        <p className="px-2 py-2 text-sm text-fg-tertiary">{NO_SESSION_CAPTURES}</p>
      ) : (
        <ol aria-label="Captures from this browser session" className="flex flex-col">
          {captures.map((capture) => (
            <SessionRow key={capture.id} capture={capture} />
          ))}
        </ol>
      )}
      <p className="border-t border-border-subtle px-2 py-1 text-xs text-fg-tertiary">{SESSION_FOOTNOTE}</p>
    </Pane>
  );
}

function SessionRow({ capture }: { capture: SessionCapture }) {
  const { result } = capture;
  const assets = result.assets.length;
  return (
    <li className="flex flex-col border-b border-border-subtle px-2 py-1 text-sm last:border-b-0">
      <span className="flex flex-wrap gap-x-2">
        <span className="font-mono tabular-nums text-fg">{clockTime(capture.at)}</span>
        <span className="text-fg">{[frameSize(result), appliedExposure(result.metadata), `${assets} ${assets === 1 ? "file" : "files"}`].join(` ${MIDDOT} `)}</span>
      </span>
      <span className="break-all font-mono text-xs text-fg-tertiary">{result.relative_dir}</span>
    </li>
  );
}
