/*
 * A copyable identifier (plan 6.1.4 connection id, 6.1.5 sha256, 6.0
 * "Platform features are feature-gated").
 *
 * The clipboard needs a secure context. With one: the short form and a Copy
 * button. Without one (a LAN http:// page): the full value in a read-only
 * field that selects itself on focus, and "Copy unavailable here: select the
 * text". No title= tooltip either way; the full value is on screen.
 */

import { useEffect, useId, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { COPY_UNAVAILABLE } from "./cameraTabModel";

function clipboardAvailable(): boolean {
  try {
    return typeof window !== "undefined" && window.isSecureContext === true && typeof navigator.clipboard?.writeText === "function";
  } catch {
    return false;
  }
}

export interface CopyValueProps {
  /** Accessible name: "Connection id", "sha256 of Camera raw". */
  label: string;
  value: string;
  /** What is shown next to the Copy button. */
  short: string;
  className?: string;
}

export function CopyValue({ label, value, short, className }: CopyValueProps) {
  // A failed write falls back to the selectable field too.
  const [canCopy, setCanCopy] = useState(clipboardAvailable);
  const [copied, setCopied] = useState(false);
  const hintId = useId();

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 2000);
    return () => clearTimeout(timer);
  }, [copied]);

  if (!canCopy) {
    return (
      <span className={cn("flex min-w-0 flex-col gap-0.5", className)}>
        <input
          readOnly
          aria-label={label}
          aria-describedby={hintId}
          value={value}
          onFocus={(event) => event.currentTarget.select()}
          className="h-6 w-full min-w-0 rounded-sm border border-border bg-surface-2 px-1 font-mono text-xs text-fg focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ring"
        />
        <span id={hintId} className="text-xs text-fg-tertiary">{COPY_UNAVAILABLE}</span>
      </span>
    );
  }

  const copy = () => {
    navigator.clipboard.writeText(value).then(
      () => setCopied(true),
      () => setCanCopy(false),
    );
  };

  return (
    <span className={cn("inline-flex min-w-0 flex-wrap items-center gap-1", className)}>
      <code className="font-mono text-xs text-fg">{short}</code>
      <Button type="button" variant="ghost" size="xs" aria-label={`Copy ${label}`} onClick={copy}>
        Copy
      </Button>
      {copied ? <span className="text-xs text-fg-tertiary">Copied</span> : null}
    </span>
  );
}
