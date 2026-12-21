import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { achernarApi } from "@/api/achernar";
import { usePrefs } from "@/lib/theme/prefs";
import {
  mountActionGates,
  mountNativeFrame,
  parseRa,
  parseDec,
  frameLabel,
  hms,
  dms,
  num,
  yesNo,
  alignmentLabel,
  ageText,
  type TargetFrame,
} from "@/lib/equipmentView";
import type { MountBlock } from "@/types/achernar";
import { GroupResult, Action, Choice, Field, Section, Facts } from "./Controls";

function setupPage(value: string | null | undefined) {
  if (!value) return null;
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}

export function MountDetail({ mount: m, camera }: { mount: MountBlock; camera: boolean }) {
  const decimal = usePrefs((s) => s.coordinateFormat) === "decimal";
  const query = useQuery({
    queryKey: ["mount", "descriptor", m.connection_id],
    queryFn: () => achernarApi.getMountDescriptor(),
    staleTime: 60000,
    retry: 1,
  });
  const descriptor = query.data?.identity?.connection_id === m.connection_id ? query.data : undefined;
  const [ra, setRa] = useState(""),
    [dec, setDec] = useState(""),
    [frame, setFrame] = useState<TargetFrame>("j2000");
  const [rate, setRate] = useState(""),
    [raGuide, setRaGuide] = useState(""),
    [decGuide, setDecGuide] = useState("");
  const native = mountNativeFrame(m, descriptor);
  const label = native ? frameLabel(native) : "Unknown epoch";
  const raJ2000 = m.ra_j2000 ?? (native === "j2000" ? m.ra : null);
  const decJ2000 = m.dec_j2000 ?? (native === "j2000" ? m.dec : null);
  const caps = descriptor?.capabilities;
  const setup = setupPage(descriptor?.identity.setup_url);
  const canFlip = m.can_flip ?? descriptor?.can_flip;
  const interfaceVersion = caps?.interface_version ?? descriptor?.identity.interface_version;
  const rates = caps?.tracking_rates?.length ? caps.tracking_rates : ["sidereal", "lunar", "solar", "king"];
  const selected = rate || rates[0];
  const g = mountActionGates(m, descriptor, frame);
  const target = { ra: parseRa(ra), dec: parseDec(dec), frame };
  const name = frame === "j2000" ? "J2000" : "Mount · " + label;
  const preview =
    name +
    " · RA " +
    hms(target.ra) +
    " (" +
    num(target.ra, 5, " h") +
    ") · Dec " +
    dms(target.dec) +
    " (" +
    num(target.dec, 5, "°") +
    ")";
  const pending = !caps ? (query.isError ? "Mount capabilities unavailable" : "Reading mount capabilities") : undefined;
  const idle = m.slewing ? "Wait for the slew to finish or abort motion." : pending;
  const problem =
    idle ??
    (frame === "j2000" && (!native || native === "unknown")
      ? "Native frame unknown. J2000 conversion unavailable."
      : target.ra === null || target.dec === null
        ? "Enter RA from 0 to <24 h and Dec from −90 to +90°."
        : undefined);
  const guideOk = [raGuide, decGuide].every((v) => v.trim() !== "" && Number.isFinite(Number(v)) && Number(v) > 0);
  return (
    <>
      <Section title="Pointing">
        <Facts
          rows={{
            ...(native !== "j2000" && {
              ["RA · " + label]: decimal ? num(m.ra, 5, " h") : hms(m.ra),
              ["Dec · " + label]: decimal ? num(m.dec, 5, "°") : dms(m.dec),
            }),
            "RA · J2000": decimal ? num(raJ2000, 5, " h") : hms(raJ2000),
            "Dec · J2000": decimal ? num(decJ2000, 5, "°") : dms(decJ2000),
            "Altitude / azimuth · horizontal": num(m.alt, 2, "°") + " / " + num(m.az, 2, "°"),
            "Hour angle": num(m.ha_h, 3, " h"),
            "Sidereal time": num(m.lst_h, 3, " h"),
            "Pier side": m.pier_side,
            Alignment: alignmentLabel(m.alignment_mode),
            "Meridian flip": yesNo(canFlip, "Capable", "Not capable"),
            "Reading age": ageText(m.age_ms),
            Tracking: yesNo(m.tracking, "On", "Off"),
            Rate: m.tracking_rate,
            Slewing: yesNo(m.slewing),
            Parked: yesNo(m.parked),
            "At home": yesNo(m.at_home),
          }}
        />
      </Section>
      <Section title="Target">
        <Choice
          label="Coordinate frame"
          value={frame}
          set={(s) => setFrame(s as TargetFrame)}
          options={{ j2000: "J2000 · converted by daemon", mount: "Mount native · " + label }}
        />
        {native === "unknown" && caps?.frame_reason && (
          <p className="text-sm text-fg-secondary">
            {caps.frame_reason.replaceAll("_", " ")}. Check the daemon’s [mount] equatorial_system_override when the
            driver cannot report its frame.
          </p>
        )}
        {frame === "mount" && (
          <p role="alert">Native input goes straight to the mount. Confirm the epoch before sending coordinates.</p>
        )}
        <div className="grid grid-cols-2 gap-2">
          <Field label={"RA · " + name} value={ra} set={setRa} placeholder="05:35:17.3" />
          <Field label={"Dec · " + name} value={dec} set={setDec} placeholder="-05:23:28" />
        </div>
        {!problem && <p className="font-mono text-sm">{preview}</p>}
        {problem && <p className="text-sm text-fg-secondary">{problem}</p>}
        <div
          className={problem ? "flex flex-wrap gap-2 [&_[data-slot=disabled-reason]]:sr-only" : "flex flex-wrap gap-2"}
        >
          <Action action="mount.slew" label="Slew" payload={target} reason={problem ?? g.goto.reason} />
          <Action
            action="mount.sync"
            label="Sync"
            payload={target}
            reason={problem ?? g.sync.reason}
            confirmation={preview + ". A wrong sync corrupts pointing for the session."}
          />
          <Action
            action="mount.center"
            label="Center"
            payload={{ ...target, max_attempts: 3, exposure_s: 5 }}
            reason={problem ?? g.center.reason ?? (!camera ? "Connect a camera for plate solving." : undefined)}
            confirmation={
              preview +
              ". Slew and take up to three 5 s plate-solving exposures. Centering may sync and slew the mount again."
            }
          />
        </div>
      </Section>
      <Section title="Motion">
        <div className="flex flex-wrap gap-2">
          <Action
            action="mount.set_tracking"
            label={m.tracking ? "Stop tracking" : "Start tracking"}
            payload={{ enabled: !m.tracking }}
            reason={pending ?? g.tracking.reason}
          />
          <Action action="mount.park" label="Park" reason={idle ?? g.park.reason} />
          <Action action="mount.unpark" label="Unpark" reason={idle ?? g.unpark.reason} />
          <Action action="mount.find_home" label="Find home" reason={idle ?? g.home.reason} />
        </div>
        <Choice
          label="Tracking rate"
          value={selected}
          set={setRate}
          options={Object.fromEntries(rates.map((r) => [r, r]))}
        />
        <Action
          action="mount.set_tracking_rate"
          label="Set rate"
          payload={{ rate: selected }}
          reason={pending ?? g.tracking.reason}
        />
        <Facts
          rows={{
            "Guide rate · RA": num(m.guide_rate_ra_arcsec_s, 3, "″/s"),
            "Guide rate · Dec": num(m.guide_rate_dec_arcsec_s, 3, "″/s"),
            "Pulse guiding": yesNo(m.is_pulse_guiding),
          }}
        />
        {caps?.can_set_guide_rates && (
          <>
            <div className="grid grid-cols-2 gap-2">
              <Field label="RA rate (″/s)" value={raGuide} set={setRaGuide} />
              <Field label="Dec rate (″/s)" value={decGuide} set={setDecGuide} />
            </div>
            <Action
              action="mount.set_guide_rates"
              label="Set guide rates"
              reason={idle ?? (!guideOk ? "Enter two positive rates." : undefined)}
              payload={{ ra_arcsec_s: Number(raGuide), dec_arcsec_s: Number(decGuide) }}
            />
          </>
        )}
      </Section>
      <Section title="Driver">
        <Facts
          rows={{
            Driver:
              [descriptor?.identity.driver_info, descriptor?.identity.driver_version].filter(Boolean).join(" ") ||
              descriptor?.identity.driver ||
              m.driver,
            Interface: interfaceVersion != null ? `v${interfaceVersion}` : null,
            DeviceState: yesNo(caps?.device_state),
          }}
        />
        {setup && (
          <a
            className="inline-flex min-h-(--hit-min) w-fit items-center text-link underline underline-offset-2"
            href={setup}
            target="_blank"
            rel="noreferrer"
          >
            Driver setup page
          </a>
        )}
        {query.isError && <p className="text-sm text-fg-secondary">Capabilities unavailable · {query.error.message}</p>}
      </Section>
      <Section title="Site">
        <Facts
          rows={{
            Latitude: num(m.site?.lat_deg, 5, "°"),
            Longitude: num(m.site?.lon_deg, 5, "°"),
            Elevation: num(m.site?.elev_m, 1, " m"),
            Source: m.site?.source,
            "Clock offset": num(m.clock_delta_s, 1, " s"),
          }}
        />
        <div className="flex flex-wrap gap-2">
          <Action
            action="mount.site_sync"
            showStatus={false}
            label="Write site to mount"
            payload={{ direction: "to_mount" }}
            reason={idle ?? g.siteSync.reason}
            confirmation="Overwrite the mount’s location with the configured site. An incorrect site affects pointing and safety limits."
          />
          <Action
            action="mount.site_sync"
            showStatus={false}
            label="Adopt mount site"
            payload={{ direction: "from_mount" }}
            reason={idle ?? g.siteSync.reason}
            confirmation="Use the mount’s location for this session. Check the coordinates before changing the site."
          />
        </div>
        <GroupResult action="mount.site_sync" target="mount" />
      </Section>
    </>
  );
}
