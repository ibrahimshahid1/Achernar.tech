/*
 * One alert banner at a time (plan 4.7): the flood summary, or the most
 * severe, then newest, unacknowledged and unshelved alert. Everything else
 * waits in the Alert Center. It sits at the top of the workspace column,
 * outside every workspace boundary, and never takes focus.
 */

import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { selectBanner, useAlertStore } from "@/lib/alerts";
import { alertActionPath } from "./alertActions";
import { BannerRow } from "./Banner";
import { useShellUi } from "./shellUi";
import { useAlertState } from "./useAlertState";

export function AlertBanner() {
  const { state, now } = useAlertState();
  const navigate = useNavigate();
  const banner = selectBanner(state, now);
  if (!banner) return null;

  if (banner.kind === "flood") {
    const { flood } = banner;
    return (
      <BannerRow
        kind="flood"
        level={flood.severity}
        title={flood.title}
        detail={flood.evidence}
        actions={
          <>
            <Button type="button" variant="outline" size="sm" onClick={() => useShellUi.getState().open("alerts")}>
              Open Alert Center
            </Button>
            <Button type="button" variant="outline" size="sm" onClick={() => useAlertStore.getState().acknowledgeAll()}>
              Acknowledge all
            </Button>
          </>
        }
      />
    );
  }

  const { alert } = banner;
  const cleared = alert.state === "cleared-unacknowledged";
  return (
    <BannerRow
      kind="alert"
      level={alert.severity}
      title={cleared ? `${alert.title} (cleared)` : alert.title}
      detail={alert.evidence}
      since={alert.since}
      now={now}
      actions={
        <>
          {alert.action && !cleared ? (
            <Button type="button" variant="outline" size="sm" onClick={() => navigate(alertActionPath(alert.action!.id))}>
              {alert.action.label}
            </Button>
          ) : null}
          <Button type="button" variant="outline" size="sm" onClick={() => useAlertStore.getState().acknowledge(alert.key)}>
            Acknowledge
          </Button>
        </>
      }
    />
  );
}
