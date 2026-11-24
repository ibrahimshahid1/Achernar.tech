/*
 * The header's theme and dimmer menu (plan 3.13): Graphite, Daylight,
 * System and Night; the dimmer slider (Night only); Density. A Radix
 * Popover, so the slider keeps normal focus handling.
 */

import { SunMoon } from "lucide-react";
import { Link } from "react-router-dom";
import { Popover as PopoverPrimitive } from "radix-ui";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { usePrefs } from "@/lib/theme/prefs";
import { DensityChoice, DimmerSlider, ThemeChoice } from "./ThemeControls";

export function ThemeMenu() {
  const night = usePrefs((s) => s.theme === "night");
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button type="button" variant="ghost" size="icon" aria-label="Theme and dimmer" data-slot="theme-menu-trigger">
          <SunMoon aria-hidden="true" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 gap-3">
        <section className="flex flex-col gap-1.5" aria-labelledby="theme-menu-theme">
          <h2 id="theme-menu-theme" className="text-micro uppercase text-fg-secondary">Theme</h2>
          <ThemeChoice />
        </section>
        {night ? (
          <section className="flex flex-col gap-1.5" aria-labelledby="theme-menu-dimmer">
            <h2 id="theme-menu-dimmer" className="text-micro uppercase text-fg-secondary">Night dimmer</h2>
            <DimmerSlider />
            <p className="text-xs text-fg-tertiary">Long-press the Night toggle for 1 s to reset the dimmer to 40%.</p>
          </section>
        ) : null}
        <section className="flex flex-col gap-1.5" aria-labelledby="theme-menu-density">
          <h2 id="theme-menu-density" className="text-micro uppercase text-fg-secondary">Density</h2>
          <DensityChoice />
          <p className="text-xs text-fg-tertiary">Touch screens always get 44 px controls.</p>
        </section>
        <PopoverPrimitive.Close asChild>
          <Link to="/settings" className="self-start text-sm text-link underline underline-offset-2">
            All settings
          </Link>
        </PopoverPrimitive.Close>
      </PopoverContent>
    </Popover>
  );
}
