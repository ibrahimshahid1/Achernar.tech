import type { StatusCamera } from "@/lib/status/mapCamera";

export function cameraIsStreaming(camera: StatusCamera | null | undefined): camera is StatusCamera {
  return (
    camera?.connected === true &&
    camera.status !== "error" &&
    camera.status !== "disconnecting" &&
    (camera.streaming ?? camera.status === "streaming")
  );
}
