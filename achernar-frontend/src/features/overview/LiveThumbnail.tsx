import { useRef } from "react";
import { StatusChip } from "@/components/instrument/StatusChip";
import { usePreviewServiceStore } from "@/lib/preview/previewService";
import { usePreviewStream } from "@/lib/preview/usePreviewStream";

const WIDTH = 384;
const HEIGHT = 256;
const THUMBNAIL_HZ = 2;
const INTERVAL_MS = 1000 / THUMBNAIL_HZ;

export function LiveThumbnail({ sourceFormat }: { sourceFormat?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const lastDraw = useRef(-Infinity);
  const transport = usePreviewServiceStore((s) => s.transport);
  const shown = usePreviewServiceStore((s) => s.frameShown);

  usePreviewStream(THUMBNAIL_HZ, {
    onFrame(frame) {
      // The service can decode faster when Observe and this view overlap.
      // Drawing has its own cap and never retains the image bitmap.
      if (frame.receivedAt - lastDraw.current < INTERVAL_MS) return;
      const context = canvasRef.current?.getContext("2d");
      if (!context) return;
      const scale = Math.min(WIDTH / frame.width, HEIGHT / frame.height);
      const width = frame.width * scale;
      const height = frame.height * scale;
      context.clearRect(0, 0, WIDTH, HEIGHT);
      context.drawImage(frame.image as CanvasImageSource, (WIDTH - width) / 2, (HEIGHT - height) / 2, width, height);
      lastDraw.current = frame.receivedAt;
    },
    onClear() {
      canvasRef.current?.getContext("2d")?.clearRect(0, 0, WIDTH, HEIGHT);
      lastDraw.current = -Infinity;
    },
  });

  return (
    <figure className="relative w-full min-w-0 max-w-72">
      <div className="relative aspect-3/2 bg-viewport">
        <canvas
          ref={canvasRef}
          width={WIDTH}
          height={HEIGHT}
          role="img"
          aria-label="Live camera thumbnail"
          className="block size-full"
          data-slot="overview-thumbnail"
        />
        {!shown && (
          <div className="absolute inset-0 grid place-items-center bg-surface-1 p-2">
            <StatusChip level="unknown" label="Waiting for preview" />
          </div>
        )}
      </div>
      {shown && (
        <figcaption className="pt-1 text-xs text-fg-secondary">
          {transport === "relay" ? "Relay snapshot" : transport === "snapshot" ? "Snapshot" : "Live preview"}
          {" · "}
          {sourceFormat === "Mono16" ? "Mono16 → asinh JPEG 8-bit" : "JPEG 8-bit"}
        </figcaption>
      )}
    </figure>
  );
}
