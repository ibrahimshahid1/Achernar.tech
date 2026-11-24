/*
 * Theme, Night dimmer and density controls (plan 3.13, 3.4, 6.6), shared by
 * the header's theme menu, the calibration prompt and Settings.
 */

import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Slider } from "@/components/ui/slider";
import { Button } from "@/components/ui/button";
import { NIGHT_LEVEL_DEFAULT, NIGHT_LEVEL_MAX, NIGHT_LEVEL_MIN, usePrefs, type Density, type ThemePref } from "@/lib/theme/prefs";
import { THEME_LABEL, THEME_ORDER, chooseTheme } from "./themeActions";
import { cn } from "@/lib/utils";
import { resetNightDimmer } from "./shellUi";

export function ThemeChoice({ id, className }: { id?: string; className?: string }) {
  const theme = usePrefs((s) => s.theme);
  return (
    <ToggleGroup
      id={id}
      type="single"
      variant="outline"
      spacing={0}
      value={theme}
      onValueChange={(value) => {
        if (value) chooseTheme(value as ThemePref);
      }}
      aria-label="Theme"
      className={cn("flex-wrap", className)}
    >
      {THEME_ORDER.map((t) => (
        <ToggleGroupItem key={t} value={t} aria-label={THEME_LABEL[t]}>
          {THEME_LABEL[t]}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}

export function DensityChoice({ id }: { id?: string }) {
  const density = usePrefs((s) => s.density);
  return (
    <ToggleGroup
      id={id}
      type="single"
      variant="outline"
      spacing={0}
      value={density}
      onValueChange={(value) => {
        if (value) usePrefs.getState().set({ density: value as Density });
      }}
      aria-label="Density"
    >
      <ToggleGroupItem value="regular">Regular</ToggleGroupItem>
      <ToggleGroupItem value="compact">Compact</ToggleGroupItem>
    </ToggleGroup>
  );
}

const percent = (level: number) => Math.round(level * 100);

/** 5 to 100% in 5% steps (plan 3.13). The value is stored per device. */
export function DimmerSlider({ id, className, showReset = true }: { id?: string; className?: string; showReset?: boolean }) {
  const level = usePrefs((s) => s.nightLevel);
  return (
    <div className={cn("flex min-w-0 items-center gap-2", className)}>
      <Slider
        id={id}
        aria-label="Night dimmer"
        min={percent(NIGHT_LEVEL_MIN)}
        max={percent(NIGHT_LEVEL_MAX)}
        step={5}
        value={[percent(level)]}
        onValueChange={(values) => {
          const v = values[0];
          if (typeof v === "number") usePrefs.getState().setNightLevel(v / 100);
        }}
        className="min-w-24 flex-1"
      />
      <output aria-live="off" className="w-10 shrink-0 text-right font-mono text-sm text-fg">{`${percent(level)}%`}</output>
      {showReset ? (
        <Button type="button" variant="outline" size="sm" onClick={resetNightDimmer} disabled={percent(level) === percent(NIGHT_LEVEL_DEFAULT)}>
          Reset to 40%
        </Button>
      ) : null}
    </div>
  );
}
