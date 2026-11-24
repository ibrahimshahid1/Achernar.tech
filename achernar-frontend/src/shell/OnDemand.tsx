/*
 * Overlays that load their code the first time they open (plan 9.5: the
 * shell's initial JS stays within budget). The palette (cmdk), shortcut help
 * and Alert Center are used on demand, so their chunks load on the first
 * open and stay mounted afterwards. Stop, banners, live regions and the
 * header are never deferred.
 */

import { lazy, Suspense, useState, type ComponentType } from "react";
import { useShellUi, type ShellOverlay } from "./shellUi";

export function onDemand(overlay: ShellOverlay, load: () => Promise<{ default: ComponentType }>): ComponentType {
  const Lazy = lazy(load);
  function OnDemandOverlay() {
    const open = useShellUi((s) => s.overlay === overlay);
    const [wanted, setWanted] = useState(open);
    // Adjusting state while rendering: the first open loads it for good.
    if (open && !wanted) setWanted(true);
    return wanted ? <Suspense fallback={null}><Lazy /></Suspense> : null;
  }
  OnDemandOverlay.displayName = `OnDemand(${overlay})`;
  return OnDemandOverlay;
}
