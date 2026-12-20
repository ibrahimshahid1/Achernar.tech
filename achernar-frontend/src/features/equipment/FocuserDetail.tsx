import { useState } from "react";
import { ageText, num, yesNo } from "@/lib/equipmentView";
import type { FocuserBlock } from "@/types/achernar";
import { Action, GroupResult, Facts, Field, Section } from "./Controls";

export function FocuserDetail({ focuser: f, busy }: { focuser: FocuserBlock; busy: boolean }) {
  const [value, set] = useState("");
  const [declared, declare] = useState(false);
  const absolute = f.absolute === true;
  const relative = f.absolute === false;
  const trusted =
    (absolute || declared) &&
    f.position != null &&
    !["emulated_restored", "emulated_origin_unknown", "unknown_after_reconnect"].includes(f.position_source ?? "");
  const locked =
    busy || f.moving || f.settling
      ? "Wait for motion, capture or settling to finish."
      : f.moving == null
        ? "Motion state unknown"
        : undefined;
  const range = (n: number) => n >= 0 && (f.max_range == null || n <= f.max_range);
  const valid = /^\d+$/.test(value.trim()) && Number.isSafeInteger(Number(value)) && range(Number(value));
  const exceeds = (steps: number) => f.max_increment != null && Math.abs(steps) > f.max_increment;
  const manual = locked ?? (f.temp_comp ? "Turn off temperature compensation before moving." : undefined);
  return (
    <>
      <Section title="Focuser">
        <Facts
          rows={{
            Position: trusted ? f.position : "Unknown",
            "Raw position": f.raw_position,
            "Position source": f.position_source?.replaceAll("_", " "),
            Moving: yesNo(f.moving),
            Settling: yesNo(f.settling),
            Mode: absolute ? "Absolute" : relative ? "Relative" : "Unknown",
            Travel: f.max_range != null ? "0 – " + f.max_range : null,
            "Max increment": f.max_increment,
            "Step size": num(f.step_size_um, 2, " µm"),
            Temperature: f.temperature == null ? "Not reported" : num(f.temperature, 1, " °C"),
            "Temperature source": f.temperature_source,
            "Temperature age": ageText(f.temperature_age_ms),
            Compensation: f.temp_comp_available ? yesNo(f.temp_comp, "On", "Off") : "Unavailable",
            Backlash: f.backlash_model?.model,
            "Backlash owner": f.backlash_owner,
            "Reading age": ageText(f.age_ms),
          }}
        />
        {f.temp_comp_available && (
          <Action
            action="focuser.set_tempcomp"
            label={f.temp_comp ? "Temp. comp. off" : "Temp. comp. on"}
            reason={locked}
            payload={{ enabled: !f.temp_comp }}
          />
        )}
      </Section>
      <Section title="Move">
        <GroupResult action="focuser.move_relative" target="focuser" />
        {relative && !trusted && (
          <p>Re-establish the origin after connecting. A restored relative position may be out of date.</p>
        )}
        <div className="flex flex-wrap gap-2">
          {[-100, -10, 10, 100].map((steps) => (
            <Action
              key={steps}
              action="focuser.move_relative"
              showStatus={false}
              payload={{ steps }}
              label={(steps > 0 ? "+" : "") + steps + " steps"}
              reason={
                manual ??
                (exceeds(steps) || (trusted && !range(f.position! + steps)) ? "Outside travel limits" : undefined)
              }
            />
          ))}
        </div>
        {(absolute || relative) && (
          <>
            <Field label={absolute ? "Absolute position" : "Declare current position"} value={value} set={set} />
            {absolute ? (
              <Action
                action="focuser.move_absolute"
                payload={{ position: Number(value) }}
                label="Move to position"
                reason={
                  manual ??
                  (!trusted
                    ? "Position unknown"
                    : !valid || exceeds(Number(value) - f.position!)
                      ? "Enter a position within travel and increment limits."
                      : undefined)
                }
              />
            ) : (
              <Action
                action="focuser.set_position"
                label="Declare origin"
                payload={{ position: Number(value) }}
                reason={locked ?? (!valid ? "Enter a valid step position." : undefined)}
                confirmation={
                  "Record the current position as " +
                  value +
                  " steps. This changes the profile without moving the focuser."
                }
                onSettled={(r) => {
                  if (r.state.startsWith("verified")) declare(true);
                }}
              />
            )}
          </>
        )}
      </Section>
    </>
  );
}
