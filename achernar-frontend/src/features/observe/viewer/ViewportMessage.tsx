/*
 * The viewport's state when no frame is shown (plan 6.1.12): one chip, at
 * most one more sentence, and one action. Observe never offers a disconnect;
 * a reconnect points at the Camera tab, devices at Equipment.
 */

import { useNavigate, useSearchParams } from "react-router-dom";
import { Empty, EmptyContent, EmptyHeader } from "@/components/ui/empty";
import { Button } from "@/components/ui/button";
import { StatusChip } from "@/components/instrument";
import { FOCUS_RING } from "@/components/instrument/tones";
import type { ObserveCamera } from "../useObserveCamera";
import { useObserveStore } from "../observeStore";
import { LiveViewStart } from "./LiveViewStart";
import type { ViewportState } from "./viewportState";

export function ViewportMessage({ state, camera }: { state: ViewportState; camera: ObserveCamera }) {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const setInspectorOpen = useObserveStore((s) => s.setInspectorOpen);

  const openCameraTab = () => {
    const next = new URLSearchParams(params);
    next.set("panel", "camera");
    setParams(next, { replace: true });
    setInspectorOpen(true);
  };

  return (
    <Empty data-slot="viewport-message" data-state={state.id} className="pointer-events-auto max-w-full gap-3 text-well-fg">
      <EmptyHeader className="max-w-md">
        <StatusChip level={state.level} label={state.label} detail={state.detail} size="md" />
        {state.note ? <p className="text-sm text-well-fg-muted">{state.note}</p> : null}
      </EmptyHeader>
      {state.action ? (
        <EmptyContent>
          {state.action === "start-live-view" ? <LiveViewStart camera={camera} /> : null}
          {state.action === "open-equipment" ? (
            <Button type="button" variant="outline" onClick={() => navigate("/equipment")} className={FOCUS_RING}>
              Open Equipment
            </Button>
          ) : null}
          {state.action === "camera-tab" ? (
            <Button type="button" variant="outline" onClick={openCameraTab} className={FOCUS_RING}>
              Reconnect in the Camera tab
            </Button>
          ) : null}
          {state.action === "diagnostics" ? (
            <Button type="button" variant="outline" onClick={() => navigate("/diagnostics")} className={FOCUS_RING}>
              Open Diagnostics
            </Button>
          ) : null}
        </EmptyContent>
      ) : null}
    </Empty>
  );
}
