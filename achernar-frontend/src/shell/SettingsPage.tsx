/*
 * Settings (plan 6.6), the M4 subset: Appearance (theme, Night dimmer,
 * density) and Keyboard (character-key shortcuts). Display, Alerts,
 * Connection, Layout and Developer arrive with the features they configure.
 */

import type { ReactNode } from "react";
import { Pane } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { usePrefs } from "@/lib/theme/prefs";
import { useShellUi } from "./shellUi";
import { DensityChoice, DimmerSlider, ThemeChoice } from "./ThemeControls";
import { PageScroll } from "./WorkspacePanes";

function Row({ label, htmlFor, labelId, hint, children }: { label: string; htmlFor?: string; labelId?: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5 border-b border-border-subtle px-4 py-3 last:border-b-0 @min-[480px]:flex-row @min-[480px]:items-start @min-[480px]:gap-4">
      <div className="flex min-w-0 flex-col gap-0.5 @min-[480px]:w-44 @min-[480px]:shrink-0">
        {htmlFor ? (
          <label htmlFor={htmlFor} id={labelId} className="text-base text-fg">{label}</label>
        ) : (
          <span id={labelId} className="text-base text-fg">{label}</span>
        )}
        {hint ? <span className="text-xs text-fg-tertiary">{hint}</span> : null}
      </div>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}

export function SettingsPage() {
  const keepScreenAwake = usePrefs((s) => s.keepScreenAwake);
  const characterShortcuts = usePrefs((s) => s.characterShortcuts);
  return (
    <PageScroll>
      <Pane title="Appearance" data-page="settings-appearance" bodyClassName="@container">
        <Row label="Theme" labelId="settings-theme-label" hint="System follows the OS between Graphite and Daylight, never Night.">
          <div role="group" aria-labelledby="settings-theme-label">
            <ThemeChoice />
          </div>
        </Row>
        <Row label="Night dimmer" htmlFor="settings-dimmer" hint="Stored on this device. Long-press the Night toggle for 1 s to reset it to 40%.">
          <DimmerSlider id="settings-dimmer" />
        </Row>
        <Row label="Density" labelId="settings-density-label" hint="Touch screens always get 44 px controls.">
          <div role="group" aria-labelledby="settings-density-label">
            <DensityChoice />
          </div>
        </Row>
      </Pane>
      <Pane title="Display" bodyClassName="@container">
        <Row
          label="Keep screen awake"
          htmlFor="settings-keep-screen-awake"
          hint="On touch devices while Observe is streaming or exposing. Where available, this uses the browser's screen wake lock."
        >
          <Switch
            id="settings-keep-screen-awake"
            checked={keepScreenAwake}
            onCheckedChange={(checked) => usePrefs.getState().set({ keepScreenAwake: checked })}
          />
        </Row>
      </Pane>
      <Pane title="Keyboard" data-page="settings-keyboard" bodyClassName="@container">
        <Row
          label="Character-key shortcuts"
          htmlFor="settings-character-shortcuts"
          hint="Single keys such as ?, G then O and Shift+N. Ctrl/Cmd+K, Ctrl/Cmd+B, Ctrl/Cmd+. and Esc always work."
        >
          <div className="flex items-center gap-3">
            <Switch
              id="settings-character-shortcuts"
              checked={characterShortcuts}
              onCheckedChange={(checked) => usePrefs.getState().set({ characterShortcuts: checked })}
            />
            <span className="text-sm text-fg-secondary">{characterShortcuts ? "On" : "Off"}</span>
            <Button type="button" variant="outline" size="sm" className="ms-auto" onClick={() => useShellUi.getState().open("help")}>
              Show shortcuts
            </Button>
          </div>
        </Row>
      </Pane>
    </PageScroll>
  );
}
