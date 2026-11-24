/*
 * The shortcut help dialog (`?`, plan 5.7): every binding the dispatcher
 * holds, global ones from the shell and pane-scoped ones from the current
 * workspace, plus the character-key setting's state.
 */

import { useSyncExternalStore } from "react";
import { Link } from "react-router-dom";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Kbd } from "@/components/ui/kbd";
import { formatShortcut, shortcuts, type Binding } from "@/lib/keyboard/shortcuts";
import { usePrefs } from "@/lib/theme/prefs";
import { useOverlay, useShellUi } from "./shellUi";

let cachedList: Binding[] = shortcuts.list();
const subscribe = (onChange: () => void) => {
  cachedList = shortcuts.list();
  return shortcuts.subscribe(() => {
    cachedList = shortcuts.list();
    onChange();
  });
};
const getList = () => cachedList;

export function ShortcutHelp() {
  const overlay = useOverlay("help");
  const bindings = useSyncExternalStore(subscribe, getList, getList);
  const characterShortcuts = usePrefs((s) => s.characterShortcuts);
  const listed = bindings.filter((b) => b.listed !== false);
  const groups = [...new Set(listed.map((b) => b.group ?? "Global"))];
  return (
    <Dialog open={overlay.open} onOpenChange={overlay.onOpenChange}>
      <DialogContent className="max-h-[85dvh] overflow-y-auto sm:max-w-lg" data-slot="shortcut-help">
        <DialogHeader>
          <DialogTitle className="text-lg">Keyboard shortcuts</DialogTitle>
          <DialogDescription className="text-sm">
            {characterShortcuts
              ? "Single-key shortcuts never fire while you type in a field."
              : "Character-key shortcuts are off. Ctrl/Cmd chords and Esc still work."}{" "}
            <Link to="/settings" className="text-link underline underline-offset-2" onClick={() => useShellUi.getState().close("help")}>
              Keyboard settings
            </Link>
          </DialogDescription>
        </DialogHeader>
        {groups.map((group) => (
          <section key={group} aria-label={group}>
            <h3 className="text-micro uppercase text-fg-secondary">{group}</h3>
            <dl className="mt-1 flex flex-col">
              {listed.filter((b) => (b.group ?? "Global") === group).map((b) => (
                <div key={b.id} className="flex items-center justify-between gap-3 border-b border-border-subtle py-1 last:border-b-0">
                  <dt className="min-w-0 text-sm text-fg">{b.label}</dt>
                  <dd className="shrink-0"><Kbd>{formatShortcut(b.keys)}</Kbd></dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </DialogContent>
    </Dialog>
  );
}
