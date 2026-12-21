/*
 * NumberField (redesign plan 7.2, 3.9, 4.5 rule 1, 4.8 "Disabled with a reason").
 *
 * A draft that commits on Enter, on blur (focus leaving the whole field) or
 * on Apply. Hardware fields pass `commitOnBlur={false}`: tabbing out of a
 * camera control must not send a command (plan 6.1.4: explicit Apply, Enter
 * also applies), so the draft stays until Apply, Enter or Escape. Escape reverts. Arrow keys step. Range errors show inline while
 * typing; a draft that cannot be parsed is reported when a commit is tried.
 * While clean, the field shows `value` (the readback for hardware), so a
 * request is never shown as applied; pass "Requested 45 s…" as `hint`.
 *
 * Step buttons appear on coarse pointers only, at the 44 px touch height,
 * and keep focus in the input. On touch in Night the in-page keypad holds its
 * own edit until Apply. Disabled always comes with a written reason.
 */

import { useId, useState, type FocusEvent, type KeyboardEvent, type ReactNode } from "react";
import { Minus, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { formatNumber, formatQuantity, NO_DATA, NO_DATA_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";
import { CLEAN, draftText, parseDraftValue, reduceDraft, type DraftEvent, type DraftState, type NumberConstraints } from "./numberFieldModel";
import { NumericInput } from "./NumericInput";
import { StatusGlyph } from "./StatusGlyph";
import { FOCUS_RING } from "./tones";

export interface NumberFieldProps {
  /** Accessible name; visible unless labelHidden. */
  label: string;
  labelHidden?: boolean;
  /** The authoritative value (readback). `null` is unknown and shows `—` as the placeholder. */
  value: number | null;
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  /** Decimals the value is rounded to and shown with. */
  precision: number;
  onCommit: (value: number) => void;
  inputMode?: "decimal" | "none";
  /** Disables the field; the reason is shown as visible text. */
  disabledReason?: string;
  /** Visible line under the field, e.g. "Requested 45 s…" while a command is in flight. */
  hint?: ReactNode;
  showApply?: boolean;
  applyLabel?: string;
  /** Commit when focus leaves the field (default). False keeps the draft until Apply or Enter. */
  commitOnBlur?: boolean;
  id?: string;
  className?: string;
  inputClassName?: string;
}

const STEP_BUTTON = "hidden size-(--control-h) shrink-0 pointer-coarse:inline-flex";

export function NumberField(props: NumberFieldProps) {
  const {
    label,
    labelHidden = false,
    value,
    min,
    max,
    step,
    unit,
    precision,
    onCommit,
    inputMode = "decimal",
    disabledReason,
    hint,
    showApply = true,
    applyLabel = "Apply",
    commitOnBlur = true,
    id,
    className,
    inputClassName,
  } = props;
  const autoId = useId();
  const inputId = id ?? `${autoId}-input`;
  const errorId = `${autoId}-error`;
  const hintId = `${autoId}-hint`;
  const reasonId = `${autoId}-reason`;
  const [draft, setDraft] = useState<DraftState>(CLEAN);
  const constraints: NumberConstraints = { min, max, step, precision, unit };
  const disabled = Boolean(disabledReason);

  const dispatch = (event: DraftEvent) => {
    const result = reduceDraft(draft, event, value, constraints);
    setDraft(result.state);
    if (result.commit !== null) onCommit(result.commit);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") {
      event.preventDefault();
      dispatch({ type: "commit" });
    } else if (event.key === "Escape" && draft.text !== null) {
      event.preventDefault();
      dispatch({ type: "revert" });
    } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      dispatch({ type: "step", direction: event.key === "ArrowUp" ? 1 : -1 });
    }
  };

  // Blur commits only when focus leaves the whole field, not when it moves to Apply or a step button.
  const onBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.target)) return;
    const next = event.relatedTarget as Node | null;
    if (next && event.currentTarget.contains(next)) return;
    if (next instanceof Element && next.closest('[data-slot="numeric-keypad"]')) return;
    if (commitOnBlur && draft.text !== null) dispatch({ type: "commit" });
  };

  const shown = draft.text ?? draftText(value, precision);
  const now = draft.text !== null ? parseDraftValue(draft.text) : value;
  const valueText =
    now === null || !Number.isFinite(now)
      ? NO_DATA_LABEL
      : unit
        ? formatQuantity(now, unit, { decimals: precision })
        : formatNumber(now, { decimals: precision });
  const describedBy = [draft.error && errorId, hint && hintId, disabledReason && reasonId].filter(Boolean).join(" ") || undefined;
  const keepFocus = (event: { preventDefault(): void }) => event.preventDefault();

  return (
    <div data-slot="number-field" className={cn("flex flex-col gap-1", className)} onBlur={onBlur}>
      <label htmlFor={inputId} className={labelHidden ? "sr-only" : cn("text-sm", disabled ? "text-fg-disabled" : "text-fg-secondary")}>
        {label}
      </label>
      <div className="flex items-center gap-1">
        <Button
          type="button"
          variant="outline"
          size="icon"
          aria-label={`Decrease ${label}`}
          disabled={disabled}
          onPointerDown={keepFocus}
          onClick={() => dispatch({ type: "step", direction: -1 })}
          className={cn(STEP_BUTTON, "disabled:text-fg-disabled", FOCUS_RING)}
        >
          <Minus aria-hidden="true" />
        </Button>
        <NumericInput
          id={inputId}
          label={label}
          nativeNumber={false}
          inputMode={inputMode}
          value={shown}
          placeholder={value === null ? NO_DATA : undefined}
          disabled={disabled}
          min={min}
          max={max}
          integer={precision === 0}
          aria-valuenow={now !== null && Number.isFinite(now) ? now : undefined}
          aria-valuetext={valueText}
          aria-invalid={draft.error ? true : undefined}
          aria-describedby={describedBy}
          data-dirty={draft.text !== null || undefined}
          onValueChange={(text) => dispatch({ type: "edit", text })}
          onKeypadApply={(text) => {
            const result = reduceDraft({ text, error: null }, { type: "commit" }, value, constraints);
            if (result.state.error !== null) return result.state.error;
            setDraft(result.state);
            if (result.commit !== null) onCommit(result.commit);
          }}
          onKeyDown={onKeyDown}
          className={cn(
            "h-(--control-h) w-24 rounded-sm border-border-strong bg-surface-2 px-2 text-right font-mono text-(length:--control-text) tabular-nums",
            "placeholder:text-fg-tertiary disabled:text-fg-disabled aria-invalid:border-status-serious",
            FOCUS_RING,
            inputClassName,
          )}
        />
        {unit ? <span className={cn("text-sm", disabled ? "text-fg-disabled" : "text-fg-secondary")}>{unit}</span> : null}
        <Button
          type="button"
          variant="outline"
          size="icon"
          aria-label={`Increase ${label}`}
          disabled={disabled}
          onPointerDown={keepFocus}
          onClick={() => dispatch({ type: "step", direction: 1 })}
          className={cn(STEP_BUTTON, "disabled:text-fg-disabled", FOCUS_RING)}
        >
          <Plus aria-hidden="true" />
        </Button>
        {showApply ? (
          <Button
            type="button"
            variant="outline"
            disabled={disabled}
            onClick={() => dispatch({ type: "commit" })}
            className={cn("h-(--control-h) px-2 text-base disabled:text-fg-disabled", FOCUS_RING)}
          >
            {applyLabel}
          </Button>
        ) : null}
      </div>
      {draft.error ? (
        <p id={errorId} data-slot="number-field-error" className="flex items-center gap-1 text-xs text-fg">
          <StatusGlyph level="caution" />
          {draft.error}
        </p>
      ) : null}
      {hint ? (
        <p id={hintId} className="text-xs text-fg-tertiary">
          {hint}
        </p>
      ) : null}
      {disabledReason ? (
        <p id={reasonId} data-slot="disabled-reason" className="text-xs text-fg-tertiary">
          {disabledReason}
        </p>
      ) : null}
    </div>
  );
}
