/*
 * The states before there is a camera to show (plan 6.0, 6.1.12). Camera,
 * Capture and Quality show the same ones:
 * - no fresh status: Unknown "No daemon link: hardware state unknown";
 * - fresh status, no camera: "No camera connected." with [Open Equipment].
 *   Connecting lives in Equipment (M5); a reconnect from this tab that is
 *   between its disconnect and its connect stays visible here.
 */

import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { CommandStatusChip } from "@/components/instrument/CommandStatusChip";
import { StatusChip } from "@/components/instrument/StatusChip";
import { Button } from "@/components/ui/button";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader } from "@/components/ui/empty";
import { REASONS, type CapabilityContext } from "@/lib/capabilities";
import { NO_CAMERA, NO_LINK, OPEN_EQUIPMENT } from "./cameraTabModel";
import { useLatestCommand } from "./useLatestCommand";

const RECONNECT_ACTIONS = ["equipment.disconnect", "equipment.connect"] as const;

export interface CameraGateProps {
  ctx: CapabilityContext;
  /** When the tab was shown: earlier finished reconnect records are not repeated here. */
  since: number;
  children: ReactNode;
}

export function CameraGate({ ctx, since, children }: CameraGateProps) {
  const reconnect = useLatestCommand(RECONNECT_ACTIONS, "camera", since);
  if (!ctx.linkLive) {
    return (
      <div data-slot="camera-state" className="px-3 py-4">
        {ctx.linkStale
          ? <StatusChip level="caution" label={REASONS.statusStale} detail="hardware state unknown" />
          : <StatusChip level="unknown" label={NO_LINK} />}
      </div>
    );
  }
  if (ctx.camera?.connected !== true) {
    return (
      <Empty data-slot="camera-state" className="rounded-none border-0 p-4">
        <EmptyHeader>
          <EmptyDescription className="text-fg">{NO_CAMERA}</EmptyDescription>
        </EmptyHeader>
        <EmptyContent>
          <Button asChild variant="outline">
            <Link to="/equipment">{OPEN_EQUIPMENT}</Link>
          </Button>
          {reconnect ? <CommandStatusChip record={reconnect} /> : null}
        </EmptyContent>
      </Empty>
    );
  }
  return <>{children}</>;
}
