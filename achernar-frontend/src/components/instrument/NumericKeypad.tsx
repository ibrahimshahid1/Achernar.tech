import { useRef, useState, type KeyboardEvent, type RefObject } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";

const KEYS = ["1", "2", "3", "Backspace", "4", "5", "6", "Clear", "7", "8", "9", "Sign", ".", "0"];

interface NumericKeypadProps {
  label: string;
  initial: string;
  min?: string | number;
  max?: string | number;
  integer: boolean;
  checkBounds: boolean;
  onApply: (value: string) => string | void;
  onClose: () => void;
  trigger: RefObject<HTMLInputElement | null>;
}

export default function NumericKeypad({ label, initial, min, max, integer, checkBounds, onApply, onClose, trigger }: NumericKeypadProps) {
  const [value, setValue] = useState(initial);
  const [error, setError] = useState<string>();
  const edited = useRef(false);
  const dismissedOutside = useRef(false);
  const display = useRef<HTMLOutputElement>(null);
  const allowNegative = min === undefined || Number(min) < 0;

  const press = (key: string) => {
    if ((key === "Sign" || key === "-") && !allowNegative) return;
    setError(undefined);
    let next = edited.current ? value : "";
    if (key === "Backspace") next = value.slice(0, -1);
    else if (key === "Sign") next = value.startsWith("-") ? value.slice(1) : `-${value}`;
    else if (key === "-") next = next.startsWith("-") ? next.slice(1) : `-${next}`;
    else if (key === "Clear") next = "";
    else if (key === "." && (integer || next.includes("."))) return;
    else next += key;
    edited.current = true;
    setValue(next);
  };

  const apply = () => {
    const number = Number(value);
    if (value !== "" && (!Number.isFinite(number) || (integer && !Number.isInteger(number)))) {
      setError(integer ? "Enter a whole number" : "Enter a number");
      return;
    }
    if (checkBounds && value !== "" && min !== undefined && number < Number(min)) {
      setError(`Minimum is ${min}`);
      return;
    }
    if (checkBounds && value !== "" && max !== undefined && number > Number(max)) {
      setError(`Maximum is ${max}`);
      return;
    }
    const failure = onApply(value);
    if (failure) setError(failure);
    else onClose();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    event.stopPropagation();
    const key = event.key;
    if (key === "Enter" && event.target === display.current) apply();
    else if (key === "Backspace" || /^[0-9.-]$/.test(key)) press(key);
    else if (key === ",") press(".");
    else return;
    event.preventDefault();
  };

  return (
    <Dialog open modal={false} onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent
        data-slot="numeric-keypad"
        className="max-h-[calc(100dvh-7rem)] max-w-[calc(100%-1rem)] gap-2 overflow-y-auto p-2"
        showCloseButton={false}
        aria-describedby={undefined}
        onKeyDown={onKeyDown}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          display.current?.focus();
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          if (!dismissedOutside.current) trigger.current?.focus();
        }}
        onInteractOutside={(event) => {
          if (event.target === trigger.current) event.preventDefault();
          else dismissedOutside.current = true;
        }}
      >
        <DialogTitle>{label}</DialogTitle>
        <output ref={display} tabIndex={-1} className="block min-w-0 truncate text-right font-mono tabular-nums">
          {value || "—"}
        </output>
        {error && <p role="alert" className="text-sm">{error}</p>}
        <div className="grid grid-cols-4 gap-1">
          {KEYS.map((key) => (
            <Button
              key={key}
              type="button"
              variant="outline"
              className="h-11 min-w-11 px-1"
              aria-label={key === "Sign" ? "Change sign" : key === "." ? "Decimal point" : key}
              disabled={key === "Sign" ? !allowNegative : key === "." && integer}
              onClick={() => press(key)}
            >
              {key === "Sign" ? "±" : key === "Backspace" ? "⌫" : key}
            </Button>
          ))}
          <Button type="button" variant="outline" className="h-11 min-w-11 px-1" onClick={onClose}>Cancel</Button>
          <Button type="button" variant="outline" className="h-11 min-w-11 px-1" onClick={apply}>Apply</Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
