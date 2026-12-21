import { useState } from "react";
import { Button } from "@/components/ui/button";
import { PanelHeader } from "@/components/instrument";
import { NumericInput } from "@/components/instrument/NumericInput";
import { STRETCH_MODES } from "@/lib/preview/stretch";
import { useObserveStore } from "../observeStore";
import { useViewerHud } from "../viewer/hudStore";
import { HistogramPanel } from "../display/HistogramPanel";

interface AdjustProps {
  label: string;
  min: number;
  max: number;
  value: number;
  onChange(value: number): void;
}

// Display integer percentages; allow a temporarily empty numeric edit.
function Adjust({ label, min, max, value, onChange }: AdjustProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const change = (text: string) => {
    const n = text.trim() ? Number(text) : Number.NaN;
    if (Number.isInteger(n) && n >= min && n <= max) onChange(n);
  };
  return (
    <div className="grid grid-cols-[5rem_minmax(0,1fr)_4rem] items-center gap-2">
      <span>{label}</span>
      <input
        type="range"
        className="h-(--control-h) w-full min-w-0 accent-link"
        aria-label={label + " slider"}
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(e.target.valueAsNumber)}
      />
      <NumericInput
        label={label}
        className="px-1 font-mono"
        min={min}
        max={max}
        step={1}
        value={draft ?? value}
        onValueChange={(text) => {
          setDraft(text);
          change(text);
        }}
        onKeypadApply={(text) => {
          if (!text) return "Enter a whole number";
          change(text);
          setDraft(null);
        }}
        onBlur={() => setDraft(null)}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
    </div>
  );
}

export default function DisplayTab() {
  const ui = useObserveStore();
  const hud = useViewerHud();
  const basic = hud.renderer === "canvas2d";
  const max = Math.max(1, Math.floor(Math.min(hud.imageWidth ?? 2, hud.imageHeight ?? 2) / 2));
  const pin = ui.pinned;
  const rgb = pin && hud.hasImage ? hud.pinnedRgb : null;
  const black = Math.round(ui.manual.black * 100),
    white = Math.round(ui.manual.white * 100);
  return (
    <div data-slot="display-tab" className="text-sm">
      <PanelHeader headingLevel={3} title="Stretch" />
      <div className="grid gap-2 p-3">
        <div role="group" aria-label="Display stretch" className="flex flex-wrap gap-1">
          {STRETCH_MODES.map((mode) => (
            <Button
              key={mode}
              size="sm"
              variant="outline"
              className="flex-1 aria-pressed:bg-selection"
              disabled={basic}
              aria-pressed={mode === (basic ? "off" : ui.stretch)}
              onClick={() => ui.setStretch(mode)}
            >
              {mode === "off" ? "Off" : mode === "boost" ? "Boost" : "Manual"}
            </Button>
          ))}
        </div>
        {!basic && ui.stretch === "manual" && (
          <>
            {(["black", "mid", "white"] as const).map((k) => (
              <Adjust
                key={k}
                label={{ black: "Black %", mid: "Mid %", white: "White %" }[k]}
                min={k === "white" ? black + 1 : k === "mid" ? 1 : 0}
                max={k === "black" ? white - 1 : k === "mid" ? 99 : 100}
                value={Math.round(ui.manual[k] * 100)}
                onChange={(v) => ui.setManual({ ...ui.manual, [k]: v / 100 })}
              />
            ))}
          </>
        )}
        <div className="flex flex-wrap gap-1">
          <Button
            size="sm"
            variant="outline"
            disabled={basic || ui.stretch !== "boost" || (!ui.locked && hud.boost !== "ok")}
            aria-pressed={!!ui.locked}
            onClick={() => ui.lockBoost(ui.locked ? null : (ui.viewer?.boostParams() ?? null))}
          >
            {ui.locked ? "Unlock Boost" : "Lock Boost"}
          </Button>
          <Button size="sm" variant="ghost" onClick={ui.resetStretch}>
            Reset
          </Button>
        </div>
        <p className="text-xs text-fg-secondary">Display only. Never changes saved data.</p>
        <p className="text-xs text-fg-secondary">
          {basic
            ? "Basic (Canvas2D) · stretch unavailable"
            : hud.renderer === "webgl2"
              ? "WebGL2"
              : "Waiting for renderer"}
        </p>
      </div>
      <PanelHeader headingLevel={3} title="Histogram" />
      <div className="p-3">
        {hud.hasImage ? <HistogramPanel /> : <p>Waiting for preview</p>}
      </div>
      <PanelHeader headingLevel={3} title="Overlays" />
      <div className="grid gap-2 p-3">
        <div className="flex flex-wrap gap-1">
          <Button
            size="sm"
            variant="outline"
            className="aria-pressed:bg-selection"
            aria-pressed={ui.crosshair}
            onClick={ui.toggleCrosshair}
          >
            Crosshair
          </Button>
          <Button
            size="sm"
            variant="outline"
            className="aria-pressed:bg-selection"
            aria-pressed={ui.grid}
            onClick={ui.toggleGrid}
          >
            Grid
          </Button>
        </div>
        {ui.crosshair && hud.hasImage && (
          <Adjust
            label="Radius px"
            min={1}
            max={max}
            value={Math.min(max, ui.radius ?? Math.max(1, Math.round(max / 6)))}
            onChange={ui.setRadius}
          />
        )}
        {pin ? (
          <>
            <p className="font-mono text-xs">
              ({pin.x}, {pin.y}) · RGB {rgb?.join(" ") ?? "—"}
            </p>
            <Button size="sm" variant="ghost" onClick={() => ui.setPinned(null)}>
              Clear pinned point
            </Button>
          </>
        ) : (
          <p className="text-xs text-fg-secondary">Click or tap the preview to pin a pixel.</p>
        )}
      </div>
    </div>
  );
}
