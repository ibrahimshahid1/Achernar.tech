import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
// Stylesheets load before App: index.css declares the cascade layer order, and
// it must come before any component CSS that names a layer (cloudValidation.css).
import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./styles/index.css";
import App from "./App";
import { TooltipProvider } from "./components/ui/tooltip";
import { StatusPump } from "./shell/StatusPump";
import { observeBrowserInstall } from "./lib/browserInstall";
import { installNightContextMenu } from "./lib/theme/nightContextMenu";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5_000,
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

// index.html shows a splash and sets data-engine="unsupported" on engines
// below the Tailwind v4 floor (redesign plan 8.7); the app must not mount over it.
if (document.documentElement.dataset.engine !== "unsupported") {
  const stopContextMenuGuard = installNightContextMenu();
  const stopBrowserInstall = observeBrowserInstall();
  import.meta.hot?.dispose(() => {
    stopContextMenuGuard();
    stopBrowserInstall?.();
  });
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode>
      <QueryClientProvider client={queryClient}>
        <TooltipProvider delayDuration={300}>
          <BrowserRouter>
            {/* The app's one 1 Hz status poll and clock (lib/telemetry/statusStore). */}
            <StatusPump />
            <App />
          </BrowserRouter>
        </TooltipProvider>
      </QueryClientProvider>
    </React.StrictMode>
  );
}
