import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { isMacPlatform } from "@/lib/keyboard/shortcuts";
import { isTauriRuntime } from "@/lib/runtime";

/** Keeping the document root in fullscreen keeps Night's guard and portals in view. */
export function DocumentFullscreen() {
  const [active, setActive] = useState(() => document.fullscreenElement === document.documentElement);
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);
  const available = document.fullscreenEnabled && typeof document.documentElement.requestFullscreen === "function";
  const fallback = isTauriRuntime() && isMacPlatform()
    ? "Press Control–Command–F for macOS fullscreen."
    : "Use immersive view in Observe when fullscreen is unavailable.";

  useEffect(() => {
    const changed = () => setActive(document.fullscreenElement === document.documentElement);
    document.addEventListener("fullscreenchange", changed);
    return () => document.removeEventListener("fullscreenchange", changed);
  }, []);

  async function toggle() {
    setPending(true);
    setFailed(false);
    try {
      if (document.fullscreenElement === document.documentElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      setFailed(true);
    } finally {
      setPending(false);
    }
  }

  if (!available) return <p className="text-xs text-fg-secondary">{fallback}</p>;
  return (
    <div className="grid gap-1">
      <Button type="button" size="sm" variant="outline" disabled={pending} onClick={() => void toggle()}>
        {active ? "Exit fullscreen" : "Enter fullscreen"}
      </Button>
      {failed ? <p role="status" className="text-xs text-fg-secondary">{fallback}</p> : null}
    </div>
  );
}
