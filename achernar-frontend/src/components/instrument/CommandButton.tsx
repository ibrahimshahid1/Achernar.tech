/*
 * CommandButton (redesign plan 4.5, 4.8, 7.2).
 *
 * One hardware action through the command runner (lib/commands/runner.ts):
 * - Availability comes from a capability predicate (lib/capabilities.ts). A
 *   disabled button carries its reason as visible text (CapabilityGate).
 * - The same action and target cannot be sent twice while one is in flight
 *   (rule 2): the button is disabled with "Already requested; waiting for the
 *   result". Abort-class actions skip that block and every other gate the
 *   button would add (rule 3); their capability decides alone.
 * - The inline CommandStatusChip shows the record: "Working… 00:12" while in
 *   flight, then the terminal words, the plain-language line and the
 *   verbatim error.
 * - After an Indeterminate outcome the same request needs an explicit
 *   confirmation (lifecycle `confirm-after-indeterminate`): a dialog that
 *   says the last one may have run, with action-named buttons and no default.
 *
 * `run` replaces the plain `runAction` call for actions with their own
 * wrapper (startLiveView patches the descriptor; capture routes through
 * captureCameraBundle). `getOptions` adds runner options at click time.
 */

import { useId, useRef, useState, type ComponentProps, type ReactNode } from "react";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { REASONS, type Capability } from "@/lib/capabilities";
import { describe, useCommandStore, type CommandRecord } from "@/lib/commands/lifecycle";
import { actionRegistry } from "@/lib/commands/registry";
import { runAction, type RunHandle, type RunOptions } from "@/lib/commands/runner";
import { cn } from "@/lib/utils";
import { CapabilityGate } from "./CapabilityGate";
import { CommandStatusChip } from "./CommandStatusChip";
import { inFlightRecord, latestRecord } from "./commandRecordModel";
import { FOCUS_RING } from "./tones";

export type CommandRunOptions = Omit<RunOptions, "payload" | "confirmed">;

export interface CommandButtonProps {
  /** A hardware action id from the registry ("camera.start_stream"). */
  action: string;
  label: string;
  /** Visible text beside the button ("RAW + JPEG + FITS bundle"). */
  secondary?: ReactNode;
  payload?: Readonly<Record<string, unknown>>;
  /** Runner options read at click time (send, subject, control, exposureSeconds). */
  getOptions?: () => CommandRunOptions;
  /** Replaces `runAction(action, …)`. `confirmed` is true after the operator chose to send again. */
  run?: (confirmed: boolean) => RunHandle;
  /** Whether the action can be sent now, and why not. */
  capability?: Capability;
  /** The duplicate-block target. Defaults to the registry's target for `payload`. */
  target?: string;
  /** Actions whose newest record (same target) the chip shows. Defaults to `[action]`. */
  statusActions?: readonly string[];
  /** Finished records created before this time are not shown. Defaults to when the button mounted. */
  statusSince?: number;
  showStatus?: boolean;
  /** Consequence to acknowledge before sending a high-risk action. */
  confirmation?: string;
  onSettled?: (record: CommandRecord) => void;
  variant?: ComponentProps<typeof Button>["variant"];
  size?: ComponentProps<typeof Button>["size"];
  className?: string;
}

export function CommandButton(props: CommandButtonProps) {
  const {
    action,
    label,
    secondary,
    payload,
    getOptions,
    run,
    capability,
    target,
    statusActions,
    statusSince,
    showStatus = true,
    onSettled,
    variant = "outline",
    size,
    className,
  } = props;
  const def = actionRegistry.hardware(action);
  const abortClass = def?.abortClass ?? false;
  const resolvedTarget = target ?? def?.target(payload ?? {}) ?? action;
  const [mountedAt] = useState(() => Date.now());
  const since = statusSince ?? mountedAt;
  const actions = statusActions ?? [action];

  const inFlight = useCommandStore((state) => inFlightRecord(state, action, resolvedTarget));
  const record = useCommandStore((state) => latestRecord(state, actions, resolvedTarget, since));
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const blocking = useCommandStore((state) => (confirmId ? state.records[confirmId] ?? null : null));

  let availability: Capability = capability ?? { ok: true };
  if (availability.ok && !abortClass && inFlight) availability = { ok: false, reason: REASONS.duplicate };

  const [review, setReview] = useState(false);
  const fire = (confirmed: boolean) => {
    if (!availability.ok) return;
    setNotice(null);
    const handle = run ? run(confirmed) : runAction(action, { ...getOptions?.(), payload, confirmed });
    if (handle.ok) {
      if (onSettled) void handle.done.then(onSettled);
    } else if (handle.reason === "duplicate") {
      setNotice(REASONS.duplicate);
    } else {
      setConfirmId(handle.blockingId);
    }
  };

  return (
    <div data-slot="command-button" data-action={action} className={cn("flex min-w-0 flex-col gap-1", className)}>
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <CapabilityGate requires={availability}>
          <Button type="button" variant={variant} size={size} onClick={() => props.confirmation ? setReview(true) : fire(false)}>
            {label}
          </Button>
        </CapabilityGate>
        {secondary ? <span className="text-sm text-fg-secondary">{secondary}</span> : null}
      </div>
      {notice ? <p className="text-xs text-fg-tertiary">{notice}</p> : null}
      {showStatus && record ? <CommandStatusChip record={record} actionLabel={def?.label} /> : null}
      {props.confirmation && (
        <AlertDialog open={review} onOpenChange={setReview}>
          <AlertDialogContent tabIndex={-1} onOpenAutoFocus={(event) => {
            event.preventDefault();
            if (event.currentTarget instanceof HTMLElement) event.currentTarget.focus();
          }}>
            <AlertDialogHeader>
              <AlertDialogTitle>{label}?</AlertDialogTitle>
              <AlertDialogDescription>{props.confirmation}</AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction disabled={!availability.ok} onClick={() => fire(false)}>{label}</AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
      <ConfirmResendDialog
        open={confirmId !== null}
        label={label}
        blocking={blocking}
        actionLabel={def?.label}
        onConfirm={() => {
          setConfirmId(null);
          fire(true);
        }}
        onCancel={() => setConfirmId(null)}
      />
    </div>
  );
}

export interface ConfirmResendDialogProps {
  open: boolean;
  /** What the operator pressed ("Capture", "ISO 800"). */
  label: string;
  /** The Indeterminate record that may have run. */
  blocking: CommandRecord | null;
  actionLabel?: string;
  onConfirm: () => void;
  onCancel: () => void;
}

/**
 * "Send again?" after an Indeterminate outcome (lifecycle rule: the same
 * request within 120 s needs the operator's choice). It names the request and
 * the consequence; focus lands on the dialog itself, not on either button.
 */
export function ConfirmResendDialog({ open, label, blocking, actionLabel, onConfirm, onCancel }: ConfirmResendDialogProps) {
  const contentRef = useRef<HTMLDivElement>(null);
  const descriptionId = useId();
  const outcome = blocking ? describe(blocking, { actionLabel }).label : null;
  return (
    <AlertDialog open={open} onOpenChange={(next) => (next ? undefined : onCancel())}>
      <AlertDialogContent
        ref={contentRef}
        tabIndex={-1}
        aria-describedby={descriptionId}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          contentRef.current?.focus();
        }}
        className={FOCUS_RING}
      >
        <AlertDialogHeader>
          <AlertDialogTitle>{`Send “${label}” again?`}</AlertDialogTitle>
          <AlertDialogDescription id={descriptionId}>
            {`The last identical request may have run on the hardware${outcome ? ` (${outcome})` : ""}. Sending it again may repeat it.`}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Do not send</AlertDialogCancel>
          <AlertDialogAction onClick={onConfirm}>Send again</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
