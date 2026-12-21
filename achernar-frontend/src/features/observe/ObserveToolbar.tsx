/*
 * Observe's toolbar (plan 6.1.3): mode [Live | Focus] (route-backed), zoom
 * (Fit, 100%, −, +, readout) or, in Focus mode, the loupe (Fit, 200%, 400%),
 * the stretch select, crosshair and grid, Freeze, Immersive, Save preview,
 * and the inspector toggle. Items overflow into the toolbar's menu at narrow
 * widths. Every toggle carries aria-pressed.
 */

import { NavLink, useLocation } from "react-router-dom";
import { useShallow } from "zustand/react/shallow";
import { Button } from "@/components/ui/button";
import { Toolbar, type ToolbarItem } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import { useShellStore } from "@/lib/layout/shellStore";
import { formatZoom } from "@/lib/preview/view";
import { cn } from "@/lib/utils";
import { LOUPE_OPTIONS, nextStretch, useObserveStore } from "./observeStore";
import { useViewerHud } from "./viewer/hudStore";
import { BASIC_RENDERER } from "./viewer/provenance";
import { SAVE_PREVIEW_NOTE } from "./viewer/savePreview";
import { WakeLockStatus } from "./viewer/WakeLockStatus";
import { StretchControl } from "./viewer/StretchControl";

export interface ObserveToolbarProps {
  mode: "live" | "focus";
  inspectorOpen: boolean;
  onToggleInspector?(): void;
  onToggleImmersive(): void;
}

const MODE_LINK =
  "inline-flex h-(--control-h) min-h-(--hit-min) items-center rounded-sm px-2 text-base text-fg-secondary hover:bg-surface-3 hover:text-fg aria-[current=page]:bg-selection aria-[current=page]:text-fg";

function ModeSwitch() {
  const { search } = useLocation();
  const params = new URLSearchParams(search);
  params.delete("panel");
  const keep = params.toString() ? `?${params.toString()}` : "";
  return (
    <nav aria-label="Observe mode" className="flex shrink-0 items-center gap-0.5 border-r border-border pr-1.5">
      <NavLink to={{ pathname: "/observe", search: keep }} end className={cn(MODE_LINK, FOCUS_RING)}>
        Live
      </NavLink>
      <NavLink to={{ pathname: "/observe/focus", search: keep }} className={cn(MODE_LINK, FOCUS_RING)}>
        Focus
      </NavLink>
    </nav>
  );
}

function IconText({ label, text, onClick, keys }: { label: string; text: string; onClick?: () => void; keys?: string }) {
  return (
    <Button
      type="button"
      variant="ghost"
      aria-label={label}
      aria-keyshortcuts={keys}
      onClick={onClick}
      className={cn("h-(--control-h) min-w-(--control-h) rounded-sm px-2 font-mono text-base text-fg", FOCUS_RING)}
    >
      {text}
    </Button>
  );
}

export function ObserveToolbar({ mode, inspectorOpen, onToggleInspector, onToggleImmersive }: ObserveToolbarProps) {
  const ui = useObserveStore(
    useShallow((s) => ({
      stretch: s.stretch,
      crosshair: s.crosshair,
      grid: s.grid,
      frozenAt: s.frozenAt,
      loupeZoom: s.loupeZoom,
      viewer: s.viewer,
      setStretch: s.setStretch,
      toggleCrosshair: s.toggleCrosshair,
      toggleGrid: s.toggleGrid,
      toggleFreeze: s.toggleFreeze,
    })),
  );
  const hud = useViewerHud(useShallow((s) => ({ zoom: s.zoom, fit: s.fit, renderer: s.renderer, hasImage: s.hasImage, boost: s.boost })));
  const immersive = useShellStore((s) => s.immersive);
  const viewer = ui.viewer;
  const frozen = ui.frozenAt !== null;
  const noFrame = !hud.hasImage && !frozen;
  const stretchAvailable = hud.renderer !== "canvas2d";

  const zoomItems: ToolbarItem[] =
    mode === "focus"
      ? LOUPE_OPTIONS.map((option) => ({
          id: `loupe-${option.label}`,
          label: option.label,
          pressed: ui.loupeZoom === option.zoom,
          onSelect: () => viewer?.loupe(option.zoom),
        }))
      : [
          { id: "fit", label: "Fit", pressed: hud.fit, onSelect: () => viewer?.fit() },
          { id: "actual", label: "100%", onSelect: () => viewer?.actual() },
          {
            id: "step-out",
            label: "Zoom out",
            onSelect: () => viewer?.zoomOut(),
            content: <IconText label="Zoom out" text="−" keys="-" onClick={() => viewer?.zoomOut()} />,
          },
          {
            id: "step-in",
            label: "Zoom in",
            onSelect: () => viewer?.zoomIn(),
            content: <IconText label="Zoom in" text="+" keys="+" onClick={() => viewer?.zoomIn()} />,
          },
          {
            id: "zoom-readout",
            label: `Zoom ${hud.zoom === null ? "—" : formatZoom(hud.zoom)}`,
            content: (
              <span data-slot="toolbar-zoom" className="shrink-0 px-1 font-mono text-sm text-fg-secondary">
                {hud.zoom === null ? "—" : formatZoom(hud.zoom)}
              </span>
            ),
          },
        ];

  const items: ToolbarItem[] = [
    ...zoomItems,
    {
      id: "stretch",
      label: `Stretch: ${ui.stretch === "boost" ? "Boost" : ui.stretch === "manual" ? "Manual" : "Off"}`,
      onSelect: () => ui.setStretch(nextStretch(ui.stretch)),
      disabledReason: stretchAvailable ? undefined : BASIC_RENDERER,
      content: (
        <StretchControl
          value={ui.stretch}
          onChange={ui.setStretch}
          available={stretchAvailable}
          reason={BASIC_RENDERER}
          noRange={hud.boost === "no-range"}
        />
      ),
    },
    { id: "crosshair", label: "Crosshair", pressed: ui.crosshair, onSelect: ui.toggleCrosshair },
    ...(mode === "live" ? [{ id: "grid", label: "Grid", pressed: ui.grid, onSelect: ui.toggleGrid }] : []),
    {
      id: "freeze",
      label: "Freeze",
      pressed: frozen,
      onSelect: () => ui.toggleFreeze(Date.now()),
      disabledReason: noFrame ? "No frame to freeze" : undefined,
    },
    { id: "immersive", label: "Immersive", pressed: immersive, onSelect: onToggleImmersive },
    {
      id: "save",
      label: `Save preview (${SAVE_PREVIEW_NOTE})`,
      onSelect: () => viewer?.save(),
      disabledReason: noFrame ? "No frame to save" : undefined,
      content: noFrame ? undefined : (
        <span className="inline-flex shrink-0 items-center gap-1">
          <Button
            type="button"
            variant="ghost"
            onClick={() => viewer?.save()}
            className={cn("h-(--control-h) rounded-sm px-2 text-base text-fg", FOCUS_RING)}
          >
            Save preview
          </Button>
          <span className="whitespace-nowrap text-xs text-fg-tertiary">{SAVE_PREVIEW_NOTE}</span>
        </span>
      ),
    },
    ...(onToggleInspector ? [{ id: "inspector", label: "Inspector", pressed: inspectorOpen, pinned: true, onSelect: onToggleInspector }] : []),
  ];

  return (
    <>
      <Toolbar label="Observe display" leading={<ModeSwitch />} items={items} />
      <WakeLockStatus />
    </>
  );
}
