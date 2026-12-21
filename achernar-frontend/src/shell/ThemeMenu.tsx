/*
 * The header's theme and dimmer menu (plan 3.13): Graphite, Daylight,
 * System and Night; the dimmer slider (Night only); Density. A Radix
 * Popover, so the slider keeps normal focus handling.
 */

import { lazy, Suspense } from "react";
import { SunMoon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

const ThemeMenuContents = lazy(() => import("./ThemeMenuContents"));

export function ThemeMenu() {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button type="button" variant="ghost" size="icon" aria-label="Theme and dimmer" data-slot="theme-menu-trigger">
          <SunMoon aria-hidden="true" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 gap-3">
        <Suspense fallback={<p>Loading appearance controls…</p>}>
          <ThemeMenuContents />
        </Suspense>
      </PopoverContent>
    </Popover>
  );
}
