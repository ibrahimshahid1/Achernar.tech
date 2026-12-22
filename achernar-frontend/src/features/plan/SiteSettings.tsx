import { useEffect, useRef, useState, type FormEvent } from "react";
import { useLocation } from "react-router-dom";
import { Pane } from "@/components/instrument/Pane";
import { NumericInput } from "@/components/instrument/NumericInput";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { parseNumberInput } from "@/lib/format";
import { usePrefs } from "@/lib/theme/prefs";
import { parseObservingSite, SITE_LIMITS, useObservingSite, type ObservingSite } from "./observingSite";

const FIELDS = [
  { id: "latitude", label: "Latitude (°)", hint: "North is positive." },
  { id: "longitude", label: "Longitude (°)", hint: "East is positive." },
  { id: "elevation", label: "Elevation (m)", hint: "Above sea level." },
] as const;

function siteDraft(site: ObservingSite | null) {
  return {
    latitude: String(site?.latitude ?? ""),
    longitude: String(site?.longitude ?? ""),
    elevation: String(site?.elevation ?? 0),
  };
}

export function SiteSettings() {
  const site = useObservingSite((state) => state.site);
  const save = useObservingSite((state) => state.save);
  const night = usePrefs((prefs) => prefs.theme === "night");
  const [draft, setDraft] = useState(() => siteDraft(site));
  const [submitted, setSubmitted] = useState(false);
  const [locating, setLocating] = useState(false);
  const [feedback, setFeedback] = useState("");
  const section = useRef<HTMLDivElement>(null);
  const { hash } = useLocation();
  const geolocation = typeof window !== "undefined" && window.isSecureContext && navigator.geolocation;
  useEffect(() => {
    if (hash === "#site") section.current?.scrollIntoView();
  }, [hash]);
  const parsed = {
    latitude: parseNumberInput(draft.latitude),
    longitude: parseNumberInput(draft.longitude),
    elevation: parseNumberInput(draft.elevation),
  };

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitted(true);
    setFeedback("");
    const valid = parseObservingSite(parsed);
    if (valid) setFeedback(save(valid) ? "Site saved." : "Site applied for this page. Browser storage is unavailable.");
  }

  function useDeviceLocation() {
    if (!geolocation || usePrefs.getState().theme === "night" || locating) return;
    setLocating(true);
    setFeedback("");
    geolocation.getCurrentPosition(
      ({ coords }) => {
        setDraft((previous) => ({
          ...previous,
          latitude: String(Number(coords.latitude.toFixed(6))),
          longitude: String(Number(coords.longitude.toFixed(6))),
        }));
        setSubmitted(false);
        setLocating(false);
        setFeedback("Device coordinates filled. Review and save your site.");
      },
      () => {
        setLocating(false);
        setFeedback("Device location is unavailable. Enter coordinates manually.");
      },
      { timeout: 10000 },
    );
  }

  return (
    <div ref={section} id="site" data-slot="site-settings">
      <Pane title="Observing site" bodyClassName="p-4">
        <form onSubmit={submit} noValidate className="grid gap-3">
          <p className="text-sm text-fg-secondary">Plan uses these coordinates for sky calculations on this device.</p>
          <div className="grid gap-3 sm:grid-cols-3">
            {FIELDS.map(({ id, label, hint }) => {
              const { min, max } = SITE_LIMITS[id];
              const value = parsed[id];
              const invalid = submitted && (value === null || value < min || value > max);
              return (
                <div key={id} className="grid content-start gap-1">
                  <Label htmlFor={`site-${id}`}>{label}</Label>
                  <NumericInput
                    id={`site-${id}`}
                    label={label}
                    value={draft[id]}
                    min={min}
                    max={max}
                    step="any"
                    aria-invalid={invalid}
                    aria-describedby={`site-${id}-hint`}
                    onValueChange={(text) => {
                      setDraft((previous) => ({ ...previous, [id]: text }));
                      setFeedback("");
                    }}
                  />
                  <p id={`site-${id}-hint`} className="text-xs text-fg-secondary">
                    {invalid ? `Enter a value from ${min} to ${max}.` : hint}
                  </p>
                </div>
              );
            })}
          </div>
          <div className="flex flex-wrap gap-2">
            <Button type="submit">Save site</Button>
            {!night && geolocation && (
              <Button type="button" variant="outline" onClick={useDeviceLocation} disabled={locating}>
                {locating ? "Finding device location…" : "Use this device’s location"}
              </Button>
            )}
            {site && (
              <Button type="button" variant="ghost" onClick={() => {
                const removed = save(null);
                setDraft(siteDraft(null));
                setSubmitted(false);
                setFeedback(removed ? "Site removed." : "Site removed for this page. Browser storage is unavailable.");
              }}>
                Remove site
              </Button>
            )}
          </div>
          {feedback && <p role="status" className="text-sm text-fg-secondary">{feedback}</p>}
        </form>
      </Pane>
    </div>
  );
}
