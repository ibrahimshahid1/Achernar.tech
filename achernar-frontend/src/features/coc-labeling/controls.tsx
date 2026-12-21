/**
 * Small native controls styled with tokens. Placeholders for the M2 shadcn
 * primitives: keep their props narrow so each can be swapped one-for-one.
 */
import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, TextareaHTMLAttributes } from "react";
import { useResolvedTheme } from "@/lib/theme/prefs";

const BUTTON = "inline-flex h-[var(--control-h)] shrink-0 items-center justify-center gap-1.5 rounded-sm border px-2 "
  + "text-base whitespace-nowrap select-none disabled:cursor-not-allowed disabled:border-border "
  + "disabled:bg-surface-1 disabled:text-fg-disabled";

const VARIANT = {
  default: "border-border-strong bg-surface-2 text-fg enabled:hover:bg-surface-3",
  primary: "border-primary bg-primary text-primary-foreground enabled:hover:border-ring",
  quiet: "border-transparent bg-transparent text-fg-secondary enabled:hover:bg-surface-2 enabled:hover:text-fg",
} as const;

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: keyof typeof VARIANT };

export function Button({ variant = "default", className = "", type = "button", ...props }: ButtonProps) {
  return <button type={type} className={`${BUTTON} ${VARIANT[variant]} ${className}`} {...props} />;
}

type ToggleProps = Omit<ButtonProps, "aria-pressed"> & { pressed: boolean };

/** A button in a toggle group; the pressed state is aria-pressed and a selection fill. */
export function ToggleButton({ pressed, className = "", ...props }: ToggleProps) {
  return (
    <Button aria-pressed={pressed}
      className={`aria-pressed:border-link enabled:aria-pressed:bg-selection enabled:aria-pressed:text-fg ${className}`} {...props} />
  );
}

export function Key({ children }: { children: ReactNode }) {
  return <kbd className="font-mono text-sm text-fg-tertiary">{children}</kbd>;
}

export function SectionTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="flex h-7 items-center justify-between gap-2">
      <h2 className="text-micro uppercase text-fg-secondary">{children}</h2>
      {aside}
    </div>
  );
}

const FIELD = "rounded-sm border border-border-strong bg-background px-2 text-base text-fg placeholder:text-fg-tertiary "
  + "disabled:border-border disabled:text-fg-disabled";

export function TextInput({ className = "", autoComplete = "off", ...props }: InputHTMLAttributes<HTMLInputElement>) {
  const night = useResolvedTheme() === "night";
  return <input autoComplete={night ? "off" : autoComplete} className={`h-[var(--control-h)] ${FIELD} ${className}`} {...props} />;
}

export function TextArea({ className = "", ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea autoComplete="off" className={`min-h-16 py-1 ${FIELD} ${className}`} {...props} />;
}

/** Verbatim error text from the review API or local_data. */
export function ErrorText({ label, message }: { label: string; message: string }) {
  return (
    <div role="alert" className="flex flex-col gap-1 border-l-2 border-status-serious bg-tint-serious px-2 py-1.5">
      <span className="text-sm font-semibold text-status-serious">{label}</span>
      <span className="font-mono text-sm break-words whitespace-pre-wrap text-fg">{message}</span>
    </div>
  );
}
