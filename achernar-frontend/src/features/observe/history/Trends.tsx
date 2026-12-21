import { useMemo, type ComponentProps } from "react";
import { TimeSeries } from "@/components/instrument/TimeSeries";
import type { SeriesSpec, TimeSeriesSource } from "@/components/instrument/timeSeriesModel";
import { useCameraDescriptor } from "@/lib/camera/cameraSession";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { measurementsSocketUrl } from "@/shell/useAlertFeed";
import { ObservePaneBoundary } from "../ObservePaneBoundary";
import {
  focuserHistory,
  measurementsHistory,
  previewHistory,
  temperatureHistory,
  useTrendState,
} from "./sessionHistory";

const CLASSICAL: SeriesSpec = { id: "hfr", label: "Classical HFR", slot: 1, unit: "px" };
const SHADOW: SeriesSpec = { id: "fqe", label: "FQE shadow", slot: 4, unit: "px", dashed: true };
const STARS: SeriesSpec = { id: "stars", label: "Stars used", slot: 3 };
const BACKGROUND: SeriesSpec = { id: "background", label: "Background", slot: 2, unit: "ADU" };
const FPS: SeriesSpec = { id: "fps", label: "Fresh preview frames", slot: 1, unit: "fps" };
const TEMPERATURE: SeriesSpec = { id: "temperature", label: "Camera temperature", slot: 2, unit: "°C" };
const POSITION: SeriesSpec = { id: "position", label: "Focuser position", slot: 3, unit: "steps" };
const SYNC_KEY = "observe-trends";
const hfr: TimeSeriesSource = {
  read: () => {
    const [time, classical, fqe] = measurementsHistory.read();
    return [time, classical, fqe];
  },
  subscribe: measurementsHistory.subscribe,
};

const seriesColumn = (index: number): TimeSeriesSource => ({
  read: () => {
    const values = measurementsHistory.read();
    return [values[0], values[index]];
  },
  subscribe: measurementsHistory.subscribe,
});

const stars = seriesColumn(3);
const background = seriesColumn(4);
const shared = { syncKey: SYNC_KEY, windowSeconds: 15 * 60, height: 124 };

function Chart(props: ComponentProps<typeof TimeSeries>) {
  return (
    <ObservePaneBoundary name={props.label.split(",")[0]}>
      <TimeSeries {...props} />
    </ObservePaneBoundary>
  );
}

export default function Trends() {
  const camera = useCameraDescriptor().descriptor;
  const frame = useStatusStore((state) => state.data?.camera?.latest_frame);
  const hasCamera = useStatusStore((state) => state.data?.camera?.connected);
  const hasFocuser = useStatusStore((state) => state.data?.focuser?.connected);
  const markers = useTrendState((state) => state.markers);
  const best = useTrendState((state) => state.best);
  const hasFqe = useTrendState((state) => state.hasFqe);
  const transitions = useMemo(() => ({ transitions: markers.map(({ at }) => at / 1000) }), [markers]);
  const focusMarkers = useMemo(
    () => ({ ...transitions, best: best ? { atSeconds: best.atMs / 1000, value: best.hfr } : null }),
    [best, transitions],
  );
  const format = frame?.format ?? camera?.formats.find((entry) => entry.index === camera.active_format_index)?.format;
  const preview = /^(m?jpe?g|rgb|bgr|yuv|yuy)/i.test(format ?? "");
  return (
    <div className="grid min-w-0 gap-2 p-2" data-slot="observe-trends">
      {preview || !measurementsSocketUrl() || !hasCamera ? (
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-fg-secondary">
          <strong>HFR · Stars · Background</strong>
          <span>
            {preview
              ? "Not measured: preview format"
              : !measurementsSocketUrl()
                ? "Measurements need a direct connection to the daemon"
                : hasCamera === false
                  ? "No camera connected"
                  : "Camera status unavailable"}
          </span>
        </div>
      ) : (
        <>
          <Chart
            {...shared}
            label={hasFqe ? "Classical HFR and FQE shadow, last 15 minutes" : "Classical HFR, last 15 minutes"}
            source={hfr}
            series={hasFqe ? [CLASSICAL, SHADOW] : [CLASSICAL]}
            markers={focusMarkers}
          />
          <Chart
            {...shared}
            label="Stars used, last 15 minutes"
            source={stars}
            series={[STARS]}
            markers={transitions}
          />
          <Chart
            {...shared}
            label="Background ADU, last 15 minutes"
            source={background}
            series={[BACKGROUND]}
            markers={transitions}
          />
        </>
      )}
      <Chart
        {...shared}
        label="Preview frames per second, last 15 minutes"
        source={previewHistory}
        series={[FPS]}
        markers={transitions}
      />
      {camera &&
        (camera.capabilities.supports_temperature ? (
          <Chart
            {...shared}
            label="Camera temperature, last 15 minutes"
            source={temperatureHistory}
            series={[TEMPERATURE]}
          />
        ) : (
          <p className="text-sm text-fg-secondary">Temperature · Not reported by this camera</p>
        ))}
      {hasFocuser && (
        <Chart {...shared} label="Focuser position, last 15 minutes" source={focuserHistory} series={[POSITION]} />
      )}
      {markers.length > 0 && (
        <dl className="text-xs text-fg-secondary">
          <dt className="font-semibold">Acquisition changes</dt>
          {markers
            .slice(-3)
            .reverse()
            .map(({ at, name }) => (
              <dd key={at} className="font-mono">
                {new Date(at).toLocaleTimeString([], { hour12: false })} · {name}
              </dd>
            ))}
        </dl>
      )}
    </div>
  );
}
