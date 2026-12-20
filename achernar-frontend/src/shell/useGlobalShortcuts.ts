/*
 * The global keys (plan 5.7), registered by the shell on the app's one
 * dispatcher (lib/keyboard/shortcuts). The shell renders outside every
 * workspace boundary, so Ctrl/Cmd+. keeps working when a workspace crashes
 * (scenario S15). Esc closes overlays (Radix handles it first) and never
 * stops hardware.
 */

import { useLayoutEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { shortcuts } from "@/lib/keyboard/shortcuts";
import { toggleNavigation } from "./navModel";
import { pressNight, useNotices, useShellUi } from "./shellUi";
import { STOP_LABEL, sendStopMotion } from "./stop";
import { WORKSPACES } from "./workspaces";

export function useGlobalShortcuts(): void {
  const navigate = useNavigate();
  const navigateRef = useRef(navigate);
  useLayoutEffect(() => {
    navigateRef.current = navigate;
  }, [navigate]);

  // The first painted shell must already accept palette, Night and Stop keys.
  useLayoutEffect(() => shortcuts.attach(window), []);

  useLayoutEffect(() => {
    const ui = () => useShellUi.getState();
    const offs = [
      shortcuts.register({ id: "palette", keys: "Mod+K", label: "Command palette", group: "Global", run: () => ui().toggle("palette") }),
      shortcuts.register({ id: "help", keys: "?", label: "Keyboard shortcuts", group: "Global", run: () => ui().toggle("help") }),
      ...WORKSPACES.map((ws) => shortcuts.register({
        id: `go.${ws.id}`,
        keys: `G ${ws.chord}`,
        label: ws.planned ? `Go to ${ws.label} (Planned)` : `Go to ${ws.label}`,
        group: "Global",
        run: () => {
          ui().close();
          navigateRef.current(ws.path);
        },
      })),
      shortcuts.register({ id: "sidebar", keys: "Mod+B", label: "Collapse or expand the sidebar", group: "Global", run: () => toggleNavigation() }),
      shortcuts.register({
        id: "night",
        keys: "Shift+N",
        label: "Enter Night. Press again within 3 s to leave",
        group: "Global",
        run: () => {
          pressNight();
        },
      }),
      shortcuts.register({
        id: "stop",
        keys: "Mod+.",
        label: STOP_LABEL,
        group: "Global",
        // Always consumed, even when nothing is connected: the reason is announced.
        run: () => {
          sendStopMotion();
        },
      }),
      shortcuts.register({
        id: "escape",
        keys: "Escape",
        label: "Close the overlay or cancel. Never stops hardware",
        group: "Global",
        run: () => {
          shortcuts.reset();
          useNotices.getState().dismiss("night-leave");
          // Not consumed: an overlay or a pane may still want it.
          return false;
        },
      }),
    ];
    return () => offs.forEach((off) => off());
  }, []);
}
