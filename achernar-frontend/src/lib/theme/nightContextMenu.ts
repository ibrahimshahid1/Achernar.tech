/** Cover standalone pages and portals as well as workspaces in the app shell. */
export function installNightContextMenu(): () => void {
  const preventNativeMenu = (event: MouseEvent) => {
    if (document.documentElement.dataset.theme === "night") event.preventDefault();
  };
  document.addEventListener("contextmenu", preventNativeMenu, true);
  return () => document.removeEventListener("contextmenu", preventNativeMenu, true);
}
