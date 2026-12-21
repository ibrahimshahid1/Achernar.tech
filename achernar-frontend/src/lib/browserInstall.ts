import { isTauriRuntime } from "./runtime";

interface InstallPrompt extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

let installPrompt: InstallPrompt | undefined;
let installed = false;
const listeners = new Set<() => void>();

function notify() {
  for (const listener of listeners) listener();
}

export function subscribeBrowserInstall(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function browserInstallStatus() {
  if (isTauriRuntime()) return "desktop";
  if (
    installed ||
    window.matchMedia("(display-mode: standalone)").matches ||
    ("standalone" in navigator && navigator.standalone === true)
  ) return "installed";
  if (!window.isSecureContext) return "insecure";
  return installPrompt ? "prompt" : "browser-menu";
}

// Capture the prompt from startup so it is available after navigating to Settings.
export function observeBrowserInstall() {
  if (!window.isSecureContext || isTauriRuntime()) return;
  const displayMode = window.matchMedia("(display-mode: standalone)");
  const onPrompt = (event: Event) => {
    const prompt = event as Partial<InstallPrompt>;
    if (typeof prompt.prompt !== "function" || !prompt.userChoice) return;
    event.preventDefault();
    installPrompt = event as InstallPrompt;
    notify();
  };
  const onInstalled = () => {
    installed = true;
    installPrompt = undefined;
    notify();
  };
  window.addEventListener("beforeinstallprompt", onPrompt);
  window.addEventListener("appinstalled", onInstalled);
  displayMode.addEventListener("change", notify);
  return () => {
    window.removeEventListener("beforeinstallprompt", onPrompt);
    window.removeEventListener("appinstalled", onInstalled);
    displayMode.removeEventListener("change", notify);
  };
}

export async function installBrowserApp() {
  if (document.documentElement.dataset.theme === "night") return;
  const prompt = installPrompt;
  installPrompt = undefined;
  notify();
  if (!prompt) return;
  await prompt.prompt();
  if ((await prompt.userChoice).outcome === "accepted") {
    installed = true;
    notify();
  }
}
