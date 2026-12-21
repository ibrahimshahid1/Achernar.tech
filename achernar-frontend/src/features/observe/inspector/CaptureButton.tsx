import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { CameraDescriptor } from "@/api/achernar";
import { CommandButton } from "@/components/instrument/CommandButton";
import { useSelectedFormat } from "@/lib/camera/cameraSession";
import { canCapture, type CapabilityContext } from "@/lib/capabilities";
import { captureGain, capturePayload, runCapture } from "../capture/captureCommand";
import { useCaptureSettings } from "../capture/captureSettings";
import { DEDICATED_STILL_SECONDARY } from "./captureModel";

export function CaptureButton({
  ctx,
  descriptor,
  compact = false,
}: {
  ctx: CapabilityContext;
  descriptor: CameraDescriptor | null;
  compact?: boolean;
}) {
  const client = useQueryClient();
  const selected = useSelectedFormat(descriptor);
  const exposure = useCaptureSettings((s) => s.exposure);
  const gain = captureGain(descriptor?.controls);
  const [since] = useState(() => Date.now());
  return (
    <CommandButton
      action="camera.capture"
      label={compact ? `Capture · ${exposure} s` : "Capture"}
      variant="default"
      secondary={descriptor?.capabilities.supports_dedicated_still && !compact ? DEDICATED_STILL_SECONDARY : undefined}
      payload={capturePayload(exposure, gain)}
      capability={canCapture(ctx, selected.format)}
      run={(confirmed) =>
        runCapture({
          client,
          descriptor,
          format: selected.format,
          exposure,
          gain,
          confirmed,
          recoverable:
            ctx.commands?.has("camera.capture_result") ??
            ctx.status?.camera?.capture_actions?.includes("camera.capture_result"),
        })
      }
      statusSince={since}
      className={compact ? "min-h-11 w-full whitespace-normal" : undefined}
    />
  );
}
