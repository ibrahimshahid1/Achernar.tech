import { lazy, Suspense, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { Drawer, DrawerClose, DrawerContent, DrawerTitle, DrawerTrigger } from "@/components/ui/drawer";
import { CommandButton } from "@/components/instrument/CommandButton";
import { StatusChip } from "@/components/instrument/StatusChip";
import { startLiveView, stopLiveView } from "@/lib/camera/cameraSession";
import { canAbortExposure, canStartLiveView, canStopLiveView } from "@/lib/capabilities";
import { formatExposure } from "@/lib/format";
import { useObserveCamera } from "../useObserveCamera";
import { CameraGate } from "./CameraGate";
import { CameraTab } from "./CameraTab";

const CaptureButton = lazy(() => import("./CaptureButton").then((m) => ({ default: m.CaptureButton })));

export function MobileCameraPanel() {
  const { session, ctx } = useObserveCamera();
  const [since] = useState(() => Date.now());
  const controls = session.descriptor?.controls ?? [];
  const iso = controls.find((c) => c.name === "iso");
  const shutter = controls.find((c) => c.name === "shutter");
  const active = ctx.camera?.streaming === true;
  return (
    <CameraGate ctx={ctx} since={since}>
      <div className="grid min-w-0 gap-2 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <strong>{ctx.status?.camera?.name ?? session.descriptor?.name ?? "Camera"}</strong>
          <StatusChip level={active ? "active" : "standby"} label={active ? "Live view" : "Connected"} />
        </div>
        {(iso || shutter) && (
          <p className="flex flex-wrap gap-3 font-mono text-sm text-fg-secondary">
            {iso && <span>ISO {iso.current}</span>}
            {shutter && <span>{formatExposure(shutter.current)}</span>}
          </p>
        )}
        <Drawer>
          <DrawerTrigger asChild>
            <Button variant="outline" className="min-h-11">
              Camera settings
            </Button>
          </DrawerTrigger>
          <DrawerContent className="h-[80dvh] min-h-0">
            <div className="flex shrink-0 items-center justify-between gap-2 px-4 py-2">
              <DrawerTitle>Camera settings</DrawerTitle>
              <DrawerClose asChild>
                <Button variant="ghost" className="min-h-11">
                  Done
                </Button>
              </DrawerClose>
            </div>
            <div className="min-h-0 flex-1 overflow-auto">
              <CameraTab />
            </div>
          </DrawerContent>
        </Drawer>
      </div>
    </CameraGate>
  );
}

export default function MobileObserveActions() {
  const client = useQueryClient();
  const { ctx, session, selected } = useObserveCamera();
  const connection = ctx.camera?.connectionId ?? null;
  const streaming = ctx.camera?.streaming === true;
  const operation = ctx.status?.camera?.operation_id;
  const [since] = useState(() => Date.now());
  return (
    <div
      data-slot="observe-mobile-actions"
      aria-label="Camera actions"
      className="grid shrink-0 grid-cols-2 items-start gap-2 border-t border-border bg-surface-1 px-2 py-1.5"
      role="group"
    >
      {ctx.camera?.exposing ? (
        <CommandButton
          action="camera.abort_exposure"
          label="Abort exposure"
          payload={operation ? { capture_id: operation } : {}}
          capability={canAbortExposure(ctx)}
          className="min-h-11 w-full whitespace-normal"
        />
      ) : (
        <CommandButton
          action={streaming ? "camera.stop_stream" : "camera.start_stream"}
          label={streaming ? "Stop live view" : "Start live view"}
          payload={streaming ? {} : { format_index: selected.index }}
          capability={streaming ? canStopLiveView(ctx) : canStartLiveView(ctx, selected.format)}
          run={(confirmed) =>
            streaming
              ? stopLiveView(client, connection, { confirmed })
              : startLiveView(client, connection, selected.index ?? 0, { confirmed })
          }
          statusSince={since}
          className="min-h-11 w-full whitespace-normal"
        />
      )}
      <Suspense fallback={<span>Loading capture…</span>}>
        <CaptureButton ctx={ctx} descriptor={session.descriptor} compact />
      </Suspense>
    </div>
  );
}
