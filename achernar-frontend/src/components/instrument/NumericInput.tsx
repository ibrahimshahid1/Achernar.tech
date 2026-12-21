import { lazy, Suspense, useRef, useState, type ComponentProps } from "react";
import { Input } from "@/components/ui/input";
import { useResolvedTheme } from "@/lib/theme/prefs";
import { useCoarsePointer } from "@/shell/usePointer";

const NumericKeypad = lazy(() => import("./NumericKeypad"));
const NUMBER_DRAFT = /^[+-]?\d*\.?\d*(?:e[+-]?\d*)?$/i;

interface NumericInputProps extends Omit<ComponentProps<typeof Input>, "type" | "value" | "onChange"> {
  label: string;
  value: string | number;
  onValueChange: (value: string) => void;
  /** A custom commit may return a validation message and keep the keypad open. */
  onKeypadApply?: (value: string) => string | void;
  nativeNumber?: boolean;
  integer?: boolean;
}

export function NumericInput({
  label, value, onValueChange, onKeypadApply = onValueChange, nativeNumber = true,
  inputMode, disabled, readOnly, onKeyDown, onBlur, min, max, step, integer = Number(step) === 1, ...props
}: NumericInputProps) {
  const night = useResolvedTheme() === "night";
  const keypad = useCoarsePointer() && night;
  const trigger = useRef<HTMLInputElement>(null);
  const [initial, setInitial] = useState<string | null>(null);
  const available = keypad && !disabled && !readOnly;
  const editing = available && initial !== null;
  if (!available && initial !== null) setInitial(null);
  const open = () => setInitial(String(value));

  return (
    <>
      <Input
        ref={trigger}
        autoComplete="off"
        spellCheck={false}
        aria-label={label}
        aria-haspopup={available ? "dialog" : undefined}
        role={night || !nativeNumber ? "spinbutton" : undefined}
        type={nativeNumber && !night ? "number" : "text"}
        inputMode={keypad ? "none" : inputMode ?? (night || !nativeNumber ? "decimal" : undefined)}
        value={value}
        disabled={disabled}
        readOnly={keypad || readOnly}
        min={min}
        max={max}
        step={step}
        aria-valuemin={min === undefined ? undefined : Number(min)}
        aria-valuemax={max === undefined ? undefined : Number(max)}
        aria-valuenow={String(value).trim() && Number.isFinite(Number(value)) ? Number(value) : undefined}
        onChange={(event) => {
          const text = event.target.value;
          if (!night || !nativeNumber || NUMBER_DRAFT.test(text)) onValueChange(text);
        }}
        onClick={available ? open : undefined}
        onBlur={editing ? undefined : onBlur}
        onKeyDown={(event) => {
          if (available && (event.key === "Enter" || event.key === " ")) {
            event.preventDefault();
            open();
          } else if (night && nativeNumber && !disabled && !readOnly && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
            event.preventDefault();
            const current = Number(value) || 0;
            const increment = Number(step) || 1;
            const next = current + (event.key === "ArrowUp" ? increment : -increment);
            onValueChange(String(Math.max(Number(min ?? -Infinity), Math.min(Number(max ?? Infinity), next))));
          } else {
            onKeyDown?.(event);
          }
        }}
        {...props}
      />
      {editing && (
        <Suspense fallback={null}>
          <NumericKeypad
            label={label}
            initial={initial}
            min={min}
            max={max}
            integer={integer}
            checkBounds={nativeNumber}
            onApply={onKeypadApply}
            onClose={() => setInitial(null)}
            trigger={trigger}
          />
        </Suspense>
      )}
    </>
  );
}
