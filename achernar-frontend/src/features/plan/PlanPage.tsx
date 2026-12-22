import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Pane } from "@/components/instrument/Pane";
import { PlannedNotice } from "@/components/instrument/PlannedNotice";
import { NumericInput } from "@/components/instrument/NumericInput";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { formatNumber, formatTimestamp, parseNumberInput } from "@/lib/format";
import { PageScroll } from "@/shell/WorkspacePanes";
import { useObservingSite, type ObservingSite } from "./observingSite";
import { TonightChart } from "./TonightChart";
import {
  modelTonight, moonNow, parseSkyTarget, TARGETS, targetAltitudes, TONIGHT_DAY, tonightStart, type SkyTarget,
} from "./tonightModel";

interface NamedTarget extends SkyTarget {
  name: string;
}

function TargetForm({ onTarget }: { onTarget: (target: NamedTarget | undefined) => void }) {
  const [catalogue, setCatalogue] = useState("manual");
  const [ra, setRa] = useState("");
  const [dec, setDec] = useState("");
  const [attempted, setAttempted] = useState(false);
  const raValue = parseNumberInput(ra);
  const decValue = parseNumberInput(dec);
  const badRa = attempted && (raValue === null || raValue < 0 || raValue >= 24);
  const badDec = attempted && (decValue === null || decValue < -90 || decValue > 90);

  function choose(name: string) {
    setCatalogue(name);
    setAttempted(false);
    const item = TARGETS.find((candidate) => candidate.name === name);
    if (!item) return;
    setRa(String(Number(item.ra.toFixed(6))));
    setDec(String(Number(item.dec.toFixed(6))));
    onTarget(item);
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAttempted(true);
    const target = parseSkyTarget(ra, dec);
    if (!target) return;
    const item = TARGETS.find((candidate) => candidate.name === catalogue);
    onTarget(item ?? { ...target, name: "Custom target" });
    setAttempted(false);
  }

  return (
    <div data-slot="plan-target" className="grid items-start gap-3 sm:grid-cols-3">
      <div className="grid gap-1">
        <Label htmlFor="plan-catalogue">Catalogue target</Label>
        <Select value={catalogue} onValueChange={choose}>
          <SelectTrigger id="plan-catalogue" className="w-full"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value="manual">Custom coordinates</SelectItem>
            {TARGETS.map(({ name }) => <SelectItem key={name} value={name}>{name}</SelectItem>)}
          </SelectContent>
        </Select>
      </div>
      <form onSubmit={submit} noValidate aria-label="Plot a target" className="grid items-start gap-3 sm:col-span-2 sm:grid-cols-2">
        <div className="grid gap-1">
          <Label htmlFor="plan-ra">Right ascension (h)</Label>
          <NumericInput id="plan-ra" label="Right ascension (h)" min={0} max={24} step="any" value={ra}
            aria-invalid={badRa} aria-describedby="plan-ra-hint"
            onValueChange={(value) => { setRa(value); setCatalogue("manual"); }} />
          <p id="plan-ra-hint" className="text-xs text-fg-secondary">{badRa ? "Enter hours from 0 to less than 24." : "J2000 decimal hours."}</p>
        </div>
        <div className="grid gap-1">
          <Label htmlFor="plan-dec">Declination (°)</Label>
          <NumericInput id="plan-dec" label="Declination (°)" min={-90} max={90} step="any" value={dec}
            aria-invalid={badDec} aria-describedby="plan-dec-hint"
            onValueChange={(value) => { setDec(value); setCatalogue("manual"); }} />
          <p id="plan-dec-hint" className="text-xs text-fg-secondary">{badDec ? "Enter degrees from −90 to 90." : "J2000 decimal degrees."}</p>
        </div>
        <div className="flex flex-wrap gap-2 sm:col-span-2">
          <Button type="submit" variant="outline">Plot target</Button>
          {(ra || dec) && <Button type="button" variant="ghost" onClick={() => {
            setRa("");
            setDec("");
            setCatalogue("manual");
            setAttempted(false);
            onTarget(undefined);
          }}>Clear target</Button>}
        </div>
      </form>
    </div>
  );
}

function EventTime({ time, absent }: { time: number | null; absent: string }) {
  if (time === null) return <span>{absent}</span>;
  return (
    <time dateTime={new Date(time).toISOString()} className="grid gap-0.5 font-mono tabular-nums">
      <span>{formatTimestamp(time, "local")}</span>
      <span className="text-xs text-fg-secondary">{formatTimestamp(time)}</span>
    </time>
  );
}

function Tonight({ site }: { site: ObservingSite }) {
  const [now, setNow] = useState(Date.now);
  const [target, setTarget] = useState<NamedTarget>();
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 30_000);
    return () => clearInterval(timer);
  }, []);

  const start = tonightStart(now, site.longitude);
  const { bands, moon, moonrise, moonset } = useMemo(() => modelTonight(site, start), [site, start]);
  const targetCurve = useMemo(() => target && targetAltitudes(site, start, target), [site, start, target]);
  const currentMoon = useMemo(() => moonNow(site, now), [site, now]);
  const nightSegments = bands.filter(({ band }) => band === "Night");
  return (
    <div className="grid gap-4 p-3 sm:p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-1 text-sm text-fg-secondary">
        <p>
          {formatNumber(site.latitude, { decimals: 3 })}°, {formatNumber(site.longitude, { decimals: 3 })}° ·{" "}
          {formatNumber(site.elevation)} m
        </p>
        <Link to="/settings#site" className="underline underline-offset-2">Edit observing site</Link>
      </div>
      <TonightChart start={start} now={now} bands={bands} moon={moon} target={targetCurve} targetName={target?.name} />
      <p className="text-xs text-fg-secondary">
        24 hours from site solar noon · {formatTimestamp(start, "local")} to {formatTimestamp(start + TONIGHT_DAY, "local")}
      </p>
      <dl className="grid gap-3 border-y border-border py-3 sm:grid-cols-2">
        <div>
          <dt className="font-medium">Moon now</dt>
          <dd data-slot="moon-now">{formatNumber(currentMoon.altitude, { decimals: 1 })}° altitude · {formatNumber(currentMoon.illumination * 100)}% illuminated</dd>
        </div>
        <div>
          <dt className="font-medium">Astronomical night</dt>
          <dd data-slot="astronomical-night">
            {nightSegments.length === 0 ? "None in this window" : nightSegments.every(({ begin, end }) => begin === start && end === start + TONIGHT_DAY)
              ? "Throughout this window"
              : nightSegments.map(({ begin, end }) => (
                <span key={begin} className="block">{formatTimestamp(begin, "local")} to {formatTimestamp(end, "local")}</span>
              ))}
          </dd>
        </div>
        <div>
          <dt className="font-medium">Moonrise</dt>
          <dd data-slot="moon-rise"><EventTime time={moonrise} absent="No rise in this window" /></dd>
        </div>
        <div>
          <dt className="font-medium">Moonset</dt>
          <dd data-slot="moon-set"><EventTime time={moonset} absent="No set in this window" /></dd>
        </div>
      </dl>
      <TargetForm onTarget={setTarget} />
    </div>
  );
}

export default function PlanPage() {
  const site = useObservingSite((state) => state.site);
  return (
    <div data-slot="plan" className="h-full min-h-0">
      <PageScroll>
        <Pane title="Tonight">
          {site ? <Tonight site={site} /> : (
            <div className="grid justify-items-start gap-2 p-4">
              <p>Set an observing site to calculate twilight, Moon and target positions.</p>
              <Button asChild variant="outline"><Link to="/settings#site">Open site settings</Link></Button>
            </div>
          )}
        </Pane>
        <Pane title="Sequencer" bodyClassName="p-4">
          <PlannedNotice feature="Sequencer" requires="a daemon sequence API" />
        </Pane>
      </PageScroll>
    </div>
  );
}
