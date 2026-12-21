/** Region first, then labels; tool and brush size; outside-region check. */
import type { Dispatch } from "react";
import { Brush, Hand, Lasso, Pentagon } from "lucide-react";
import { NumericInput } from "@/components/instrument/NumericInput";
import { Button, Key, SectionTitle, ToggleButton } from "./controls";
import type { LayerStats } from "./layers";
import { Status } from "./StatusGlyph";
import {
  BRUSH_MAX, BRUSH_MIN, brushToSlider, LABEL_PAINTS, REGION_PAINTS, sliderToBrush, TOOLS,
  type Paint, type Tool, type ToolAction, type ToolState,
} from "./tools";

const SWATCH: Record<Paint, string> = {
  "region-in": "border border-fg-secondary bg-transparent",
  "region-out": "border border-border-strong bg-viewport",
  sky: "bg-chart-1",
  cloud: "bg-chart-2",
  contamination: "bg-chart-3",
  unknown: "border border-dashed border-fg-tertiary bg-transparent",
};

const TOOL_ICON: Record<Tool, typeof Brush> = { brush: Brush, polygon: Pentagon, lasso: Lasso, pan: Hand };

function count(n: number): string {
  return n.toLocaleString("en-US").replace(/,/g, "\u00a0");
}

function percent(n: number, total: number): string {
  return total ? `${((100 * n) / total).toFixed(1)}%` : "—";
}

interface Props {
  tools: ToolState;
  dispatch: Dispatch<ToolAction>;
  stats: LayerStats | null;
  totalPixels: number;
  readOnly: boolean;
  blockReason: string | null;
  polygonPoints: number;
  onClosePolygon: () => void;
  onCancelPolygon: () => void;
  onClearOutside: () => void;
}

export function ToolPanel({ tools, dispatch, stats, totalPixels, readOnly, blockReason, polygonPoints,
  onClosePolygon, onCancelPolygon, onClearOutside }: Props) {
  const regionPixels = stats?.regionPixels ?? 0;
  const paintButton = (id: Paint, label: string, key: string, disabled = false) => (
    <ToggleButton key={id} pressed={tools.paint === id} disabled={readOnly || disabled}
      onClick={() => dispatch({ type: "paint", paint: id })} className="justify-start">
      <span aria-hidden className={`size-3 shrink-0 rounded-sm ${SWATCH[id]}`} />
      <span className="flex-1 text-left">{label}</span>
      <Key>{key}</Key>
    </ToggleButton>
  );
  return (
    <div className="flex flex-col gap-4 p-3">
      <section className="flex flex-col gap-1.5">
        <SectionTitle aside={<span className="font-mono text-sm text-fg-secondary">{count(regionPixels)} px · {percent(regionPixels, totalPixels)}</span>}>
          1 · Usable-sky region
        </SectionTitle>
        <p className="text-sm text-fg-secondary">
          Draw this first, from the image alone. Mark where the frame shows sky; leave out horizon, trees, buildings,
          the lens or dew-shield edge and dark corners. Dimmed areas are outside the region.
        </p>
        <div className="grid grid-cols-1 gap-1">
          {REGION_PAINTS.map((p) => paintButton(p.id, p.label, p.key))}
        </div>
      </section>

      <section className="flex flex-col gap-1.5">
        <SectionTitle>2 · Labels</SectionTitle>
        <p className="text-sm text-fg-secondary">
          Label only what you can see clearly. Leave uncertain pixels unknown. Labels are painted only inside the region.
        </p>
        <div className="grid grid-cols-1 gap-1">
          {LABEL_PAINTS.map((p) => paintButton(p.id, p.label, p.key, p.id !== "unknown" && regionPixels === 0))}
        </div>
        {stats && (
          <dl className="grid grid-cols-[1fr_auto] gap-x-2 font-mono text-sm text-fg-secondary">
            <dt>Sky</dt><dd className="text-right">{count(stats.sky)}</dd>
            <dt>Cloud</dt><dd className="text-right">{count(stats.cloud)}</dd>
            <dt>Contamination</dt><dd className="text-right">{count(stats.contamination)}</dd>
            <dt>Labelled in region</dt><dd className="text-right">{percent(stats.labelled - stats.outside, regionPixels)}</dd>
          </dl>
        )}
        {blockReason && !readOnly && <p className="text-sm text-status-caution">{blockReason}</p>}
      </section>

      <section className="flex flex-col gap-1.5">
        <SectionTitle>Tool</SectionTitle>
        <div className="grid grid-cols-2 gap-1" role="group" aria-label="Tool">
          {TOOLS.map((t) => {
            const Icon = TOOL_ICON[t.id];
            return (
              <ToggleButton key={t.id} pressed={tools.tool === t.id} onClick={() => dispatch({ type: "tool", tool: t.id })}
                className="justify-start" disabled={readOnly && t.id !== "pan"}>
                <Icon aria-hidden className="size-4" strokeWidth={1.5} />
                <span className="flex-1 text-left">{t.label}</span>
                <Key>{t.key}</Key>
              </ToggleButton>
            );
          })}
        </div>
        <div className="flex flex-col gap-1 text-sm text-fg-secondary">
          <span className="flex items-center justify-between">
            <span>Brush diameter <Key>[ ]</Key></span>
            <span className="flex items-center gap-1">
              <NumericInput label="Brush diameter in pixels" min={BRUSH_MIN} max={BRUSH_MAX} step={1} value={tools.brushSize}
                onValueChange={(value) => dispatch({ type: "brushSize", size: Number(value) })}
                onKeypadApply={(value) => {
                  if (!value) return "Enter a whole number";
                  dispatch({ type: "brushSize", size: Number(value) });
                }}
                className="h-6 w-16 rounded-sm bg-background text-right font-mono text-sm pointer-coarse:h-(--control-h)" />
              <span>px</span>
            </span>
          </span>
          <input type="range" min={0} max={100} value={brushToSlider(tools.brushSize)} aria-label="Brush diameter"
            onChange={(e) => dispatch({ type: "brushSize", size: sliderToBrush(Number(e.target.value)) })}
            className="w-full accent-primary" />
        </div>
        {tools.tool === "polygon" && (
          <div className="flex flex-col gap-1 text-sm text-fg-secondary">
            <p>Click to add corners. Click the first corner, double-click or press Enter to fill. Esc cancels; Backspace removes the last corner.</p>
            <div className="flex gap-1">
              <Button onClick={onClosePolygon} disabled={polygonPoints < 3}>Fill polygon ({polygonPoints})</Button>
              <Button onClick={onCancelPolygon} disabled={polygonPoints === 0}>Cancel</Button>
            </div>
          </div>
        )}
        {tools.tool === "lasso" && <p className="text-sm text-fg-secondary">Drag around an area; releasing fills it.</p>}
        <p className="text-sm text-fg-tertiary">Wheel zooms about the cursor. Hold Space, or use the middle button, to pan.</p>
      </section>

      {stats && stats.outside > 0 && (
        <section className="flex flex-col gap-1.5 border-l-2 border-status-critical bg-tint-critical p-2">
          <Status kind="serious">
            <span className="font-semibold text-fg">{count(stats.outside)} labelled px outside the region</span>
          </Status>
          <p className="text-sm text-fg-secondary">
            Shown in red. local_data refuses labels outside the region, so this sample cannot be saved until they are
            unknown again or the region covers them.
          </p>
          <Button onClick={onClearOutside} disabled={readOnly}>Set those pixels to unknown</Button>
        </section>
      )}
      {stats && stats.invalid > 0 && (
        <Status kind="serious">{count(stats.invalid)} mask pixels hold a value outside the ontology</Status>
      )}
    </div>
  );
}
