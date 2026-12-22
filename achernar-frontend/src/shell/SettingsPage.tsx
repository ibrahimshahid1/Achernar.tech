import { useState, useSyncExternalStore, type ReactNode } from "react";
import { Pane } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { browserInstallStatus, installBrowserApp, subscribeBrowserInstall } from "@/lib/browserInstall";
import { deploymentProfile } from "@/lib/deploymentProfile";
import { env } from "@/env";
import { relayInterlockApplies, relayTransportConfigured, useRelayControl } from "@/lib/relaySession";
import { SiteSettings } from "@/features/plan/SiteSettings";
import { LAYOUT_KEY } from "@/features/observe/layout/observeLayout";
import { NIGHT_LEVEL_MAX, NIGHT_LEVEL_MIN, NIGHT_LEVEL_STEP, usePrefs, useResolvedTheme } from "@/lib/theme/prefs";
import { alertToneSupported, criticalToneArmed, muteCriticalTone, testCriticalTone } from "./alertTone";
import RelayRigChoice from "./RelayRigChoice";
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
  const timeFormat = usePrefs((s) => s.timeFormat);
  const coordinateFormat = usePrefs((s) => s.coordinateFormat);
  const raw = usePrefs((s) => s.rawInspectors);
  const [resetMessage, setResetMessage] = useState("");
  function resetLayout() {
    try {
      localStorage.removeItem(LAYOUT_KEY);
      usePrefs.getState().set({ sidebarCollapsed: false });
      setResetMessage("Pane layouts reset.");
    } catch {
      setResetMessage("This browser did not allow the saved layout to be reset.");
    }
  }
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
        <Row label="Time" htmlFor="settings-time">
          <Select value={timeFormat} onValueChange={(value) => usePrefs.getState().set({ timeFormat: value === "local" ? "local" : "both" })}>
            <SelectTrigger id="settings-time"><SelectValue /></SelectTrigger>
            <SelectContent><SelectItem value="both">UTC and local</SelectItem><SelectItem value="local">Local only</SelectItem></SelectContent>
          </Select>
        </Row>
        <Row label="Coordinates" htmlFor="settings-coordinates">
          <Select value={coordinateFormat} onValueChange={(value) => usePrefs.getState().set({ coordinateFormat: value === "decimal" ? "decimal" : "sexagesimal" })}>
            <SelectTrigger id="settings-coordinates"><SelectValue /></SelectTrigger>
            <SelectContent><SelectItem value="sexagesimal">Sexagesimal</SelectItem><SelectItem value="decimal">Decimal</SelectItem></SelectContent>
          </Select>
        </Row>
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
      <AlertsSettings />
      <ConnectionSettings />
      <Pane title="Layout" bodyClassName="@container">
        <Row label="Pane layouts" hint="Restore the default sizes, collapsed panes and navigation width.">
          <Button type="button" variant="outline" onClick={resetLayout}>Reset pane layouts</Button>
          {resetMessage ? <p role="status" className="mt-2 text-sm text-fg-secondary">{resetMessage}</p> : null}
        </Row>
      </Pane>
      <Pane title="Developer" bodyClassName="@container">
        <Row label="Show raw payloads in inspectors" htmlFor="settings-raw">
          <Switch id="settings-raw" checked={raw} onCheckedChange={(enabled) => usePrefs.getState().set({ rawInspectors: enabled })} />
        </Row>
      </Pane>
      <SiteSettings />
    </PageScroll>
  );
}

function AlertsSettings() {
  const [toneEnabled, setToneEnabled] = useState(criticalToneArmed);
  const [toneError, setToneError] = useState(false);
  const vibrate = usePrefs((s) => s.criticalVibration);
  const floor = usePrefs((s) => s.criticalNightFloor);
  const vibrationSupported = typeof navigator !== "undefined" && typeof navigator.vibrate === "function";
  async function changeTone(test: boolean) {
    setToneError(false);
    try {
      if (test) await testCriticalTone();
      else await muteCriticalTone();
      setToneEnabled(criticalToneArmed());
    } catch {
      setToneError(true);
    }
  }

  return (
    <Pane title="Alerts" bodyClassName="@container">
      <Row label="Critical alert tone" hint="Testing the tone enables it for this tab.">
        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" variant="outline" disabled={!alertToneSupported()} onClick={() => void changeTone(true)}>Test tone</Button>
          {toneEnabled ? <Button type="button" variant="outline" onClick={() => void changeTone(false)}>Mute tone</Button> : null}
          <span role="status" className="text-sm text-fg-secondary">
            {toneError ? "The browser could not play the tone." : !alertToneSupported() ? "Audio is unavailable." : toneEnabled ? "Tone enabled" : "Tone off"}
          </span>
        </div>
      </Row>
      <Row label="Critical alert vibration" htmlFor="settings-vibrate" hint={vibrationSupported ? undefined : "Vibration is unavailable on this device."}>
        <Switch id="settings-vibrate" disabled={!vibrationSupported} checked={vibrationSupported && vibrate}
          onCheckedChange={(enabled) => usePrefs.getState().set({ criticalVibration: enabled })} />
      </Row>
      <Row label="Critical alert Night dimmer floor" htmlFor="settings-critical-floor" hint="Raises the dimmer level while a Critical alert is unacknowledged.">
        <div className="grid gap-2">
          <Switch id="settings-critical-floor" checked={floor !== null}
            onCheckedChange={(enabled) => usePrefs.getState().set({ criticalNightFloor: enabled ? 0.4 : null })} />
          {floor !== null ? (
            <div className="flex items-center gap-2">
              <Slider value={[floor]} min={NIGHT_LEVEL_MIN} max={NIGHT_LEVEL_MAX} step={NIGHT_LEVEL_STEP}
                aria-label="Minimum Night brightness during a Critical alert"
                onValueChange={([value]) => usePrefs.getState().set({ criticalNightFloor: value })} />
              <span className="font-mono text-sm">{Math.round(floor * 100)}%</span>
            </div>
          ) : null}
        </div>
      </Row>
    </Pane>
  );
}

function ConnectionSettings() {
  const profile = deploymentProfile();
  const relay = relayTransportConfigured();
  const controlEnabled = useRelayControl((s) => s.enabled);
  return (
    <Pane title="Connection" bodyClassName="@container">
      <Row label="Deployment profile">
        <p>{profile.label} · {profile.commands}</p>
        <p className="text-sm text-fg-secondary wrap-anywhere">{relay ? env.cloudApiBase : env.daemonApiBase}</p>
      </Row>
      {relay ? <Row label="Relay rig"><RelayRigChoice /></Row> : null}
      {relayInterlockApplies() ? (
        <Row label="Enable control for this session" htmlFor="settings-relay-control" hint="The relay has no authentication. This interlock prevents accidental commands. Access to the relay remains unchanged.">
          <Switch id="settings-relay-control" checked={controlEnabled} onCheckedChange={(enabled) => useRelayControl.setState({ enabled })} />
        </Row>
      ) : null}
      <BrowserInstallSetting />
    </Pane>
  );
}

function BrowserInstallSetting() {
  const status = useSyncExternalStore(subscribeBrowserInstall, browserInstallStatus);
  const night = useResolvedTheme() === "night";
  const [failed, setFailed] = useState(false);
  if (status === "desktop") return null;
  return (
    <Row label="Install app">
      {status === "installed" ? <p role="status">Achernar is installed.</p> : null}
      {status === "insecure" ? (
        <p className="text-sm text-fg-secondary">Open this rig over HTTPS to install Achernar on this device.</p>
      ) : null}
      {status === "browser-menu" ? (
        <p className="text-sm text-fg-secondary">
          Use Install this site as an app or Add to Home Screen in your browser menu when available.
        </p>
      ) : null}
      {status === "prompt" && night ? (
        <p className="text-sm text-fg-secondary">Switch out of Night to open the browser’s install prompt.</p>
      ) : null}
      {status === "prompt" && !night ? (
        <Button type="button" variant="outline" onClick={() => {
          setFailed(false);
          void installBrowserApp().catch(() => setFailed(true));
        }}>
          Install Achernar
        </Button>
      ) : null}
      {failed && status !== "installed" ? <p role="status" className="text-sm text-fg-secondary">The browser could not open the install prompt.</p> : null}
      {status !== "installed" ? (
        <p className="mt-1 text-xs text-fg-tertiary">For Night without browser bars, use fullscreen from the theme menu if available.</p>
      ) : null}
    </Row>
  );
}
