/*
 * The shell's two live regions (plan 4.7, 9.4), mounted at startup in a
 * visually hidden container that belongs to the shell, not to the status bar
 * (phones hide the status bar).
 *
 * - role="status" (polite): state changes.
 * - role="alert" (assertive): new or escalated Serious and Critical alerts
 *   only (`newAssertiveAlerts`).
 *
 * Alerts never take focus.
 */

import { useEffect } from "react";
import { newAssertiveAlerts, useAlertStore } from "@/lib/alerts";
import { usePrefs } from "@/lib/theme/prefs";
import { announce, useAnnouncer } from "./shellUi";

function applyNightFloor(): void {
  const { theme, criticalNightFloor } = usePrefs.getState();
  const root = document.documentElement;
  const critical = theme === "night" && criticalNightFloor !== null && Object.values(useAlertStore.getState().entries)
    .some((entry) => entry.severity === "critical" && entry.acknowledgedAt === null && entry.state !== "cleared");
  if (critical && criticalNightFloor !== null) root.style.setProperty("--critical-night-floor", String(criticalNightFloor));
  else root.style.removeProperty("--critical-night-floor");
}

export function LiveRegions() {
  const polite = useAnnouncer((s) => s.polite);
  const assertive = useAnnouncer((s) => s.assertive);

  useEffect(() => {
    applyNightFloor();
    const unsubscribeAlerts = useAlertStore.subscribe((next, prev) => {
      const fresh = newAssertiveAlerts(prev, next, Date.now());
      if (fresh.length > 0) announce(fresh.map((alert) => `${alert.title}. ${alert.evidence}`).join(" "), "assertive");
      if (fresh.some((alert) => alert.severity === "critical")) {
        if (usePrefs.getState().criticalVibration) navigator.vibrate?.(300);
        void import("./alertTone").then(({ soundCriticalTone }) => soundCriticalTone()).catch(() => undefined);
      }
      if (next.entries !== prev.entries && usePrefs.getState().criticalNightFloor !== null) applyNightFloor();
    });
    const unsubscribePrefs = usePrefs.subscribe((next, prev) => {
      if (next.criticalNightFloor !== prev.criticalNightFloor || next.theme !== prev.theme) applyNightFloor();
    });
    return () => {
      unsubscribeAlerts();
      unsubscribePrefs();
      document.documentElement.style.removeProperty("--critical-night-floor");
    };
  }, []);

  return (
    <div data-slot="live-regions" className="sr-only">
      <div role="status" aria-live="polite" aria-atomic="true" data-live="polite">
        {polite ? <span key={polite.seq}>{polite.text}</span> : null}
      </div>
      <div role="alert" aria-live="assertive" aria-atomic="true" data-live="assertive">
        {assertive ? <span key={assertive.seq}>{assertive.text}</span> : null}
      </div>
    </div>
  );
}
