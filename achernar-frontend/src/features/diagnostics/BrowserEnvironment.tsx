import { useState } from "react";
import { useWindowClass } from "@/lib/layout/useWindowClass";
import { usePrefs, useResolvedTheme } from "@/lib/theme/prefs";
import { Facts } from "./Facts";

function webglProbe() {
  try {
    const context = document.createElement("canvas").getContext("webgl2");
    context?.getExtension("WEBGL_lose_context")?.loseContext();
    return !!context;
  } catch {
    return false;
  }
}

const support = (available: boolean) => (available ? "Supported" : "Unavailable");

export function BrowserEnvironment() {
  const [hasWebGl] = useState(webglProbe);
  const theme = useResolvedTheme();
  const density = usePrefs((prefs) => prefs.density);
  const size = useWindowClass();
  const touch = window.matchMedia?.("(pointer: coarse)").matches ?? false;
  return (
    <Facts
      items={{
        WebGL2: support(hasWebGl),
        "CSS color-mix()": support(CSS.supports("color", "color-mix(in srgb, red, black)")),
        "CSS @property": support("CSSPropertyRule" in window),
        "Secure context": window.isSecureContext ? "Yes" : "No",
        "Screen Wake Lock": support(window.isSecureContext && "wakeLock" in navigator),
        "Fullscreen API": support(
          document.fullscreenEnabled && typeof document.documentElement.requestFullscreen === "function",
        ),
        "CSS SVG filter syntax": support(CSS.supports("filter", "url(#probe)")),
        OffscreenCanvas: support("OffscreenCanvas" in window),
        Theme: theme,
        Density: touch ? "Touch" : density,
        "Window class": size.compactHeight ? `${size.width} · compact height` : size.width,
      }}
    />
  );
}
