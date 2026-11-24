/*
 * ControlField (redesign plan 4.5 rule 1, 6.1.4, 7.2).
 *
 * One generated camera control (`descriptor.controls[]`):
 * - bool → Switch;
 * - selection → the Radix Select (never a native <select>, so Night stays
 *   in-page): the choice index is submitted, its label shown;
 * - numeric → NumberField with min, max and step and an explicit Apply
 *   (Enter applies too);
 * - read-only → the value and a "read-only" tag.
 *
 * Every editor shows the camera's value (`param.current`, the readback),
 * never the request. A commit clears the draft at once, so after a refusal
 * the field shows whatever the camera reported on the re-read, not the
 * refused value (CameraControls kept the refused draft typed in). The
 * request and its outcome are the lifecycle record's chip under the field:
 * "Requested ISO 800…", then "Applied 800" or "Applied 248 (asked 250)".
 *
 * Laid out against its own width: label and editor side by side from 360 px,
 * stacked below that.
 */

import { useId, type ReactNode } from "react";
import type { CamParam } from "@/api/achernar";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import type { CommandRecord } from "@/lib/commands/lifecycle";
import { cn } from "@/lib/utils";
import { CommandStatusChip } from "./CommandStatusChip";
import {
  controlFieldKind,
  controlLabel,
  controlPrecision,
  controlStep,
  controlUnit,
  controlValueText,
  UNKNOWN_CHOICE,
} from "./controlFieldModel";
import { NumberField } from "./NumberField";
import { FOCUS_RING } from "./tones";

export interface ControlFieldProps {
  param: CamParam;
  /** Sends the new value: the choice index for a selection, 0/1 for a switch. */
  onCommit: (value: number) => void;
  /** The newest lifecycle record for this control, if any. */
  record?: CommandRecord | null;
  /** Disables the editor; shown as visible text under it. */
  disabledReason?: string | null;
  className?: string;
}

const ROW = "grid grid-cols-1 items-center gap-x-3 gap-y-1 @min-[360px]:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]";

export function ControlField({ param, onCommit, record, disabledReason, className }: ControlFieldProps) {
  const id = useId();
  const labelId = `${id}-label`;
  const reasonId = `${id}-reason`;
  const label = controlLabel(param);
  const kind = controlFieldKind(param);
  const reason = disabledReason || undefined;
  const disabled = reason !== undefined;
  const index = Math.round(param.current);

  const reasonLine = reason ? (
    <p id={reasonId} data-slot="disabled-reason" className="text-xs text-fg-tertiary @min-[360px]:col-start-2">
      {reason}
    </p>
  ) : null;

  let editor: ReactNode;
  switch (kind) {
    case "read-only":
      editor = (
        <div className={ROW}>
          <span id={labelId} className="text-sm text-fg-secondary">{label}</span>
          <span className="flex min-w-0 items-center gap-2 @min-[360px]:justify-end">
            <span className="font-mono text-sm tabular-nums text-fg">
              {controlValueText(param, param.current)}
            </span>
            <span data-slot="read-only-tag" className="rounded-sm border border-border px-1 text-xs text-fg-tertiary">
              read-only
            </span>
          </span>
        </div>
      );
      break;

    case "bool": {
      const on = param.current > 0.5;
      editor = (
        <div className={ROW}>
          <span id={labelId} className={cn("text-sm", disabled ? "text-fg-disabled" : "text-fg-secondary")}>{label}</span>
          <span className="flex items-center gap-2 @min-[360px]:justify-end">
            <Switch
              aria-label={label}
              aria-describedby={reason ? reasonId : undefined}
              checked={on}
              disabled={disabled}
              onCheckedChange={(checked) => onCommit(checked ? 1 : 0)}
            />
            <span className={cn("text-sm", disabled ? "text-fg-disabled" : "text-fg")}>{on ? "on" : "off"}</span>
          </span>
          {reasonLine}
        </div>
      );
      break;
    }

    case "selection":
      editor = (
        <div className={ROW}>
          <span id={labelId} className={cn("text-sm", disabled ? "text-fg-disabled" : "text-fg-secondary")}>{label}</span>
          <Select value={String(index)} disabled={disabled} onValueChange={(value) => onCommit(Number(value))}>
            <SelectTrigger
              aria-label={label}
              aria-describedby={reason ? reasonId : undefined}
              className={cn("w-full min-w-0 rounded-sm", FOCUS_RING)}
            >
              <SelectValue>{param.choices[index] ?? `#${index}`}</SelectValue>
            </SelectTrigger>
            <SelectContent>
              {param.choices.map((choice, i) => (
                <SelectItem key={`${choice}-${i}`} value={String(i)} disabled={UNKNOWN_CHOICE.test(choice)}>
                  {choice}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {reasonLine}
        </div>
      );
      break;

    case "number":
      editor = (
        <NumberField
          label={label}
          value={Number.isFinite(param.current) ? param.current : null}
          min={param.min}
          max={param.max}
          step={controlStep(param)}
          unit={controlUnit(param)}
          precision={controlPrecision(param.step)}
          onCommit={onCommit}
          commitOnBlur={false}
          disabledReason={reason}
        />
      );
      break;
  }

  return (
    <div data-slot="control-field" data-control={param.name} className={cn("@container flex min-w-0 flex-col gap-1 px-2 py-1", className)}>
      {editor}
      {record ? <CommandStatusChip record={record} /> : null}
    </div>
  );
}
