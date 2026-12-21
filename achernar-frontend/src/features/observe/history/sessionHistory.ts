import type { QueryClient } from "@tanstack/react-query";
import { create } from "zustand";
import { useAlertStore } from "@/lib/alerts";
import { descriptorKey, type CameraSessionData } from "@/lib/camera/cameraSession";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { usePreviewStats } from "@/lib/preview/stats";
import { createHistory } from "@/lib/telemetry/history";
import { useStatusStore, type StatusState } from "@/lib/telemetry/statusStore";
import { useVisionFeedStore, visionObservationFresh } from "@/lib/telemetry/visionObservation";
import { measurementsSocketUrl } from "@/shell/useAlertFeed";
import type { EquipmentState } from "@/types/achernar";
import { alertRow, recordSessionEvent } from "./activityModel";

export const sessionStartedAt = Date.now();
export const measurementsHistory = createHistory(["hfr", "fqe", "stars", "background"]);
export const previewHistory = createHistory(["fps"]);
export const temperatureHistory = createHistory(["temperature"]);
export const focuserHistory = createHistory(["position"]);

export interface BestFocus {
  hfr: number;
  atMs: number;
}

interface TrendState {
  best: BestFocus | null;
  measuring: boolean;
  hasFqe: boolean;
  markers: readonly { at: number; name: string }[];
}

export const useTrendState = create<TrendState>(() => ({ best: null, measuring: false, hasFqe: false, markers: [] }));
let measuredAfter = -Infinity;

function resetBest() {
  measuredAfter = useVisionFeedStore.getState().latest?.timestampMs ?? Date.now();
  useTrendState.setState({ best: null });
}

export function useFocusTrend() {
  return { best: useTrendState((state) => state.best), resetBest };
}

type CameraState = "streaming" | "exposing" | "processing" | "error" | "idle" | "off" | "unknown";

const cameraLabels: Readonly<Record<CameraState, string>> = {
  streaming: "Live view",
  exposing: "Exposing · est.",
  processing: "Processing",
  error: "Camera error",
  idle: "Idle",
  off: "Disconnected",
  unknown: "Camera state unknown",
};

function cameraState(status: EquipmentState | undefined): CameraState {
  if (!status) return "unknown";
  const camera = status.camera;
  if (camera?.status === "error") return "error";
  if (camera?.exposing || camera?.status === "exposing" || status.busy?.exposing) return "exposing";
  if (camera?.status === "processing" || camera?.status === "downloading") return "processing";
  if (camera?.streaming || camera?.status === "streaming") return "streaming";
  return camera?.connected ? "idle" : "off";
}

function linkState(status: StatusState, everLive: boolean) {
  if (status.data) return "Live";
  if (status.failed || status.lastGood?.daemon_connected === false) {
    return everLive ? "Lost" : "Not connected";
  }
  return everLive ? "Stale" : "Connecting";
}

const SETTINGS = [
  ["exposure", "Exposure"],
  ["gain", "Gain"],
  ["iso", "ISO"],
] as const;

type Settings = {
  connection: string | null;
  format: string | null;
  exposure: number | null;
  gain: number | null;
  iso: number | null;
};

const emptySettings: Settings = { connection: null, format: null, exposure: null, gain: null, iso: null };

export function settingsChanges(previous: Settings, next: Settings): string[] {
  if (previous.connection !== next.connection) return ["Camera connection"];
  const changes: string[] = [];
  if (previous.format !== null && next.format !== null && previous.format !== next.format)
    changes.push("Stream format");
  for (const [key, label] of SETTINGS) {
    if (previous[key] !== null && next[key] !== null && previous[key] !== next[key]) changes.push(label);
  }
  return changes;
}

/**
 * One sampling pass per shared clock tick. History is independent of the
 * active workspace and never reads retained or stale hardware numbers.
 */
export function acquireObserveHistory(client: QueryClient): () => void {
  let lastAt = -Infinity;
  let lastCamera: CameraState | null = null;
  let lastLink: string | null = null;
  let everLive = false;
  let previousSettings = emptySettings;
  let lastMeasurements: number | null = null;

  const update = (status: StatusState) => {
    const at = status.now;
    if (at - lastAt < 500) return;
    lastAt = at;
    const seconds = at / 1000;
    const camera = status.data?.camera;
    const phase = cameraState(status.data);
    if (status.data) everLive = true;
    const link = linkState(status, everLive);
    if (phase !== lastCamera) {
      recordSessionEvent({
        at,
        id: `camera:${phase}:${at}`,
        source: "Camera",
        device: "camera",
        action: phase,
        level: phase === "error" ? "serious" : phase === "unknown" ? "unknown" : phase === "off" ? "off" : "active",
        label: cameraLabels[phase],
        detail: phase === "error" ? (camera?.last_error ?? null) : null,
      });
    }
    if (link !== lastLink) {
      recordSessionEvent({
        at,
        id: `link:${link}:${at}`,
        source: "Link",
        device: null,
        action: link,
        level: link === "Lost" ? "serious" : link === "Stale" ? "stale" : link === "Live" ? "normal" : "unknown",
        label: link,
        detail: null,
      });
    }
    lastCamera = phase;
    lastLink = link;

    const connection = camera?.connected ? (camera.connection_id ?? camera.name ?? "connected") : null;
    const descriptor =
      connection === null
        ? undefined
        : client.getQueryData<CameraSessionData>(descriptorKey(camera?.connection_id ?? null))?.descriptor;
    const activeFormat = descriptor?.streaming
      ? descriptor.formats.find((entry) => entry.index === descriptor.active_format_index)
      : undefined;
    const frame = camera?.latest_frame;
    const format = frame?.format ?? activeFormat?.format;
    const dimensions = frame ?? activeFormat;
    const reportedFormat = format ? [format, dimensions?.width, dimensions?.height].join("/") : null;
    if (status.data) {
      const previous = previousSettings.connection === connection ? previousSettings : emptySettings;
      const controlValue = (name: string) => descriptor?.controls.find((item) => item.name === name)?.current ?? null;
      const next: Settings = {
        connection,
        format: reportedFormat ?? previous.format,
        exposure: camera?.exposure_s ?? controlValue("exposure") ?? controlValue("shutter") ?? previous.exposure,
        gain: camera?.gain ?? controlValue("gain") ?? previous.gain,
        iso: controlValue("iso") ?? previous.iso,
      };
      const changes = settingsChanges(previousSettings, next);
      if (changes.length > 0) {
        const markers = useTrendState
          .getState()
          .markers.filter((marker) => marker.at >= at - 3600_000)
          .slice(-499);
        useTrendState.setState({ best: null, markers: [...markers, { at, name: changes.join(", ") }] });
        // The latest observation could still describe the old camera or settings.
        measuredAfter = useVisionFeedStore.getState().latest?.timestampMs ?? -Infinity;
        measurementsHistory.pushGap(seconds);
      }
      previousSettings = next;
    }

    const latest = useVisionFeedStore.getState().latest;
    const measurementAt = latest?.timestampMs ?? null;
    const newReading = measurementAt !== null && measurementAt !== lastMeasurements && measurementAt > measuredAfter;
    const obs =
      connection &&
      camera?.streaming &&
      measurementsSocketUrl() &&
      !/^(m?jpe?g|rgb|bgr|yuv|yuy)/i.test(format ?? previousSettings.format ?? "") &&
      visionObservationFresh(latest, at)
        ? latest
        : null;
    const measuring = !!obs && obs.status !== "AnalysisUnavailable";
    if (measuring !== useTrendState.getState().measuring) useTrendState.setState({ measuring });
    if (obs && newReading) {
      if (obs.fqeHfrPx !== null && !useTrendState.getState().hasFqe) useTrendState.setState({ hasFqe: true });
      measurementsHistory.push(seconds, {
        hfr: obs.hfrPx,
        fqe: obs.fqeHfrPx,
        stars: obs.starCountUsed,
        // Trend only values that share verified native ADU provenance.
        background:
          obs.backgroundProvenance === "current" && obs.background?.units?.toLowerCase() === "adu"
            ? obs.background.level
            : null,
      });
      lastMeasurements = measurementAt;
      const best = useTrendState.getState().best;
      if (measurementAt !== null && obs.hfrPx !== null && obs.hfrPx > 0 && (!best || best.hfr > obs.hfrPx)) {
        useTrendState.setState({ best: { hfr: obs.hfrPx, atMs: measurementAt } });
      }
    } else if (!obs || measurementAt === null || measurementAt <= measuredAfter) {
      measurementsHistory.pushGap(seconds);
    }

    const preview = usePreviewStats.getState();
    const previewFresh = preview.lastFreshFrameAt !== null && at - preview.lastFreshFrameAt <= 3000;
    previewHistory.push(seconds, { fps: connection && previewFresh ? preview.fps : null });
    temperatureHistory.push(seconds, {
      temperature: connection && descriptor?.capabilities.supports_temperature ? camera?.temperature : null,
    });
    const focuser = status.data?.focuser;
    const positionKnown =
      focuser?.position_source !== "emulated_restored" &&
      focuser?.position_source !== "emulated_origin_unknown" &&
      focuser?.position_source !== "unknown_after_reconnect";
    focuserHistory.push(seconds, { position: focuser?.connected && positionKnown ? focuser.position : null });
  };

  const subscriptions = [
    useStatusStore.subscribe((state, previous) => {
      if (state.now !== previous.now) update(state);
    }),
    useAlertStore.subscribe((state, previous) => {
      if (state.entries === previous.entries) return;
      for (const entry of Object.values(state.entries)) {
        if (previous.entries[entry.key]?.raisedAt !== entry.raisedAt)
          recordSessionEvent(alertRow(entry, entry.raisedAt));
      }
    }),
    useSessionCaptures.subscribe((state, previous) => {
      if (state.captures === previous.captures) return;
      for (const capture of state.captures) {
        if (capture.at < sessionStartedAt || previous.captures.some(({ id }) => id === capture.id)) continue;
        recordSessionEvent({
          id: `capture:${capture.id}`,
          at: capture.at,
          source: "Capture",
          device: "camera",
          action: capture.id,
          label: "Capture saved",
          level: "normal",
          detail: `${capture.result.width} × ${capture.result.height} · ${capture.result.assets.length} assets`,
        });
      }
    }),
  ];
  return () => subscriptions.forEach((release) => release());
}
