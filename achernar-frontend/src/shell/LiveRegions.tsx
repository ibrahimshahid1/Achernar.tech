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
import { announce, useAnnouncer } from "./shellUi";

export function LiveRegions() {
  const polite = useAnnouncer((s) => s.polite);
  const assertive = useAnnouncer((s) => s.assertive);

  useEffect(() => useAlertStore.subscribe((next, prev) => {
    const fresh = newAssertiveAlerts(prev, next, Date.now());
    if (fresh.length > 0) announce(fresh.map((alert) => `${alert.title}. ${alert.evidence}`).join(" "), "assertive");
  }), []);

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
