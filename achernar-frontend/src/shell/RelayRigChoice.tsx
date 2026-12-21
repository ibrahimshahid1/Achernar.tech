import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { achernarApi } from "@/api/achernar";
import { Button } from "@/components/ui/button";
import { selectedRelayDaemonId, switchRelayRig } from "@/lib/relaySession";

export default function RelayRigChoice() {
  const current = selectedRelayDaemonId();
  const [switchError, setSwitchError] = useState(false);
  const { data: rigs, isPending, isError, refetch } = useQuery({
    queryKey: ["relay", "rigs"],
    queryFn: () => achernarApi.listDaemons(),
    retry: false,
    staleTime: 5_000,
  });

  function choose(id: string | null) {
    try {
      switchRelayRig(id);
    } catch {
      setSwitchError(true);
    }
  }

  return (
    <div className="grid gap-1.5" aria-label="Relay rigs">
      <Button type="button" variant={current ? "outline" : "secondary"} className="justify-start" aria-pressed={!current} onClick={() => choose(null)}>
        Automatic rig
      </Button>
      {isPending ? <p role="status" className="text-sm text-fg-secondary">Loading relay rigs…</p> : null}
      {isError ? <Button type="button" variant="outline" onClick={() => void refetch()}>Retry loading rigs</Button> : null}
      {rigs?.length === 0 ? <p className="text-sm text-fg-secondary">No rigs registered with this relay.</p> : null}
      {rigs?.map((rig) => (
        <Button
          key={rig.id}
          type="button"
          variant={current === rig.id ? "secondary" : "outline"}
          className="h-auto justify-between gap-2 py-2 text-start whitespace-normal"
          aria-pressed={current === rig.id}
          disabled={!rig.is_connected && current !== rig.id}
          onClick={() => choose(rig.id)}
        >
          <span className="min-w-0 wrap-anywhere">
            {rig.site_name ? `${rig.site_name} · ${rig.hardware_id}` : rig.hardware_id}
          </span>
          {!rig.is_connected ? <span className="text-xs text-fg-secondary">Offline</span> : null}
        </Button>
      ))}
      {current && rigs && !rigs.some((rig) => rig.id === current) ? (
        <p className="text-sm text-fg-secondary">The selected rig is unavailable. Choose an online rig or use Automatic rig.</p>
      ) : null}
      {switchError ? <p role="alert" className="text-sm text-fg">The browser blocked saving the rig selection for this tab.</p> : null}
    </div>
  );
}
