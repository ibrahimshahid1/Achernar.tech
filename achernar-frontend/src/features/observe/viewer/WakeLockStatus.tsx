import { useEffect, useState } from "react";
import { StatusChip } from "@/components/instrument/StatusChip";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { usePrefs } from "@/lib/theme/prefs";

export function WakeLockStatus() {
  const enabled = usePrefs((s) => s.keepScreenAwake);
  const active = useStatusStore((s) => !!(s.data?.camera?.streaming || s.data?.camera?.exposing));
  const [state, setState] = useState<"held" | "released" | "unavailable">("released");
  const requested = enabled && active && window.matchMedia("(pointer: coarse)").matches;
  const supported = window.isSecureContext && typeof navigator.wakeLock?.request === "function";

  useEffect(() => {
    if (!requested || !supported) return;
    let disposed = false;
    let requesting = false;
    let lock: WakeLockSentinel | undefined;
    const onRelease = () => {
      if (!disposed) setState("released");
    };
    const acquire = async () => {
      if (document.visibilityState !== "visible" || requesting || (lock && !lock.released)) return;
      requesting = true;
      try {
        const result = await navigator.wakeLock.request("screen");
        if (disposed) {
          await result.release();
          return;
        }
        lock = result;
        lock.addEventListener("release", onRelease, { once: true });
        setState(lock.released ? "released" : "held");
      } catch {
        if (!disposed) setState("unavailable");
      } finally {
        requesting = false;
      }
    };
    void acquire();
    document.addEventListener("visibilitychange", acquire);
    return () => {
      disposed = true;
      document.removeEventListener("visibilitychange", acquire);
      if (lock && !lock.released) {
        lock.removeEventListener("release", onRelease);
        void lock.release().catch(() => undefined);
      }
    };
  }, [requested, supported]);

  if (!requested) return null;
  return (
    <div className="px-2 text-sm">
      {!supported || state === "unavailable" ? (
        <StatusChip
          level="unsupported"
          label={
            window.isSecureContext
              ? "Screen wake lock unavailable. Set the device’s auto-lock instead."
              : "Keep-awake needs HTTPS. Set the device’s auto-lock instead."
          }
        />
      ) : state === "held" ? (
        <StatusChip level="active" label="Screen kept awake" />
      ) : null}
    </div>
  );
}
