/*
 * Holds the app's one 1 Hz status poll and clock (lib/telemetry/statusStore)
 * from main.tsx, so the shell's header, status bar, alert feed and Stop, and
 * every workspace, read one running poll that never restarts on a route
 * change.
 *
 * The pages outside the shell (the dev-only component lab and the COC
 * labelling page) have no use for daemon status and never polled it, so the
 * pump is released there: the lab's gate fails on any network error.
 */

import { useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { useLocation } from "react-router-dom";
import { acquireStatusPump } from "@/lib/telemetry/statusStore";

/** Routes rendered outside the AppShell (App.tsx). */
const OUTSIDE_SHELL_PATHS: readonly string[] = ["/__lab", "/label"];

function isOutsideShell(pathname: string): boolean {
  return OUTSIDE_SHELL_PATHS.some((p) => pathname === p || pathname.startsWith(`${p}/`));
}

export function StatusPump() {
  const client = useQueryClient();
  const outside = isOutsideShell(useLocation().pathname);
  useEffect(() => (outside ? undefined : acquireStatusPump(client)), [client, outside]);
  return null;
}
