import { env } from "@/env";
import { isTauriRuntime } from "./runtime";
import { relayTransportConfigured, selectedRelayDaemonId } from "./relaySession";

export interface DeploymentProfile {
  label: string;
  commands: "Direct daemon HTTP" | "Django relay";
  directDaemonAllowed: boolean;
  /** Same-origin forwarding over HTTPS. */
  httpsProxy: boolean;
  insecureLan: boolean;
}

function loopback(host: string) {
  return host === "localhost" || host === "localhost." || /^127(?:\.\d{1,3}){3}$/.test(host) || host === "[::1]";
}

export function describeDeployment(input: {
  pageUrl: string;
  daemonUrl: string;
  relay: boolean;
  tauri: boolean;
  directOptIn: boolean;
  relayPinned: boolean;
}): DeploymentProfile {
  const page = new URL(input.pageUrl);
  let daemon: URL | null;
  try {
    daemon = new URL(input.daemonUrl, page);
  } catch {
    daemon = null;
  }
  const local = loopback(page.hostname) && daemon !== null && loopback(daemon.hostname);
  const sameOrigin = daemon !== null && page.origin === daemon.origin;
  const httpsProxy = page.protocol === "https:" && sameOrigin;
  const insecureLan = page.protocol === "http:" && !loopback(page.hostname);
  const directDaemonAllowed =
    !input.relayPinned &&
    (daemon?.protocol === "https:" ||
      (daemon?.protocol === "http:" && page.protocol !== "https:") ||
      (local && daemon?.protocol === "http:")) &&
    (input.tauri || !input.relay || input.directOptIn || local || sameOrigin);
  let label = "Remote relay";
  if (input.tauri) label = "Desktop app";
  else if (local && !input.relayPinned) label = "Same-machine browser";
  else if (httpsProxy && !input.relayPinned) label = "LAN · HTTPS proxy";
  else if (insecureLan && !input.relayPinned) label = "LAN · plain HTTP";
  else if (!input.relay) label = "Direct browser";

  return {
    label,
    commands: input.relay ? "Django relay" : "Direct daemon HTTP",
    directDaemonAllowed,
    httpsProxy: httpsProxy && !input.relayPinned,
    insecureLan,
  };
}

export function deploymentProfile(): DeploymentProfile {
  const relay = relayTransportConfigured();
  return describeDeployment({
    pageUrl: typeof window === "undefined" ? "http://localhost/" : window.location.href,
    daemonUrl: env.daemonApiBase,
    relay,
    tauri: isTauriRuntime(),
    directOptIn: env.enableBrowserDirectDaemon,
    relayPinned: relay && selectedRelayDaemonId() !== null,
  });
}
