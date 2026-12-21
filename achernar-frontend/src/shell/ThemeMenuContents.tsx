import { Link } from "react-router-dom";
import { Popover as PopoverPrimitive } from "radix-ui";
import { usePrefs } from "@/lib/theme/prefs";
import { DocumentFullscreen } from "./DocumentFullscreen";
import { DensityChoice, DimmerSlider, ThemeChoice } from "./ThemeControls";

export default function ThemeMenuContents() {
  const night = usePrefs((s) => s.theme === "night");
  return (
    <>
      <section className="flex flex-col gap-1.5" aria-labelledby="theme-menu-theme">
        <h2 id="theme-menu-theme" className="text-micro uppercase text-fg-secondary">
          Theme
        </h2>
        <ThemeChoice />
      </section>
      {night ? (
        <section className="flex flex-col gap-1.5" aria-labelledby="theme-menu-dimmer">
          <h2 id="theme-menu-dimmer" className="text-micro uppercase text-fg-secondary">
            Night dimmer
          </h2>
          <DimmerSlider />
          <p className="text-xs text-fg-tertiary">Long-press the Night toggle for 1 s to reset the dimmer to 40%.</p>
        </section>
      ) : null}
      <section className="flex flex-col gap-1.5" aria-labelledby="theme-menu-density">
        <h2 id="theme-menu-density" className="text-micro uppercase text-fg-secondary">
          Density
        </h2>
        <DensityChoice />
        <p className="text-xs text-fg-tertiary">Touch screens always get 44 px controls.</p>
      </section>
      <DocumentFullscreen />
      <PopoverPrimitive.Close asChild>
        <Link to="/settings" className="self-start text-sm text-link underline underline-offset-2">
          All settings
        </Link>
      </PopoverPrimitive.Close>
    </>
  );
}
