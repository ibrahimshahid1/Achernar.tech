/*
 * WorkspaceBoundary and PaneBoundary (redesign plan D22, 7.2, 1.3).
 *
 * An error boundary plus Suspense, so a crashed or loading pane never takes
 * the header, Stop or the status bar with it. Never wrap the shell header in
 * one (D22). Both fallbacks are static: "Loading <name>…" while suspended (no
 * spinner, no skeleton), and on an error a Serious chip, "Hardware state is
 * unchanged.", the error text and a reload action that remounts the children
 * with fresh state.
 *
 * `onError` receives the error and component stack; the Activity log hooks in
 * there once it exists (M3/M6). Nothing here takes focus or uses role="alert":
 * alert announcements belong to the shell's live regions (plan 4.7).
 */

import { Component, Fragment, Suspense, type ErrorInfo, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { describeError } from "./describeError";
import { StatusChip } from "./StatusChip";
import { FOCUS_RING } from "./tones";

type BoundaryKind = "workspace" | "pane";

export interface BoundaryProps {
  /** What the boundary protects, in words: "Viewer", "Trends", "Observe". */
  name: string;
  children: ReactNode;
  onError?: (error: unknown, info: ErrorInfo) => void;
  className?: string;
}

/** Plan 6.0 (D22): a crashed pane never means the rig changed. */
export const HARDWARE_UNCHANGED = "Hardware state is unchanged.";

const RELOAD_LABEL: Record<BoundaryKind, string> = { workspace: "Reload workspace", pane: "Reload pane" };

function ErrorFallback({ kind, name, error, onReload, className }: { kind: BoundaryKind; name: string; error: unknown; onReload: () => void; className?: string }) {
  return (
    <div
      data-slot="boundary-error"
      data-kind={kind}
      className={cn(
        "flex flex-col items-start gap-2 bg-surface-1 p-3 text-sm text-fg",
        kind === "workspace" && "min-h-full p-6",
        className,
      )}
    >
      <StatusChip level="serious" label={`${name} failed to render`} size="md" />
      <p className="text-sm text-fg">{HARDWARE_UNCHANGED}</p>
      <p className="max-w-full break-words font-mono text-xs text-fg-tertiary">{describeError(error)}</p>
      <Button type="button" variant="outline" onClick={onReload} className={cn("h-(--control-h) px-2 text-base", FOCUS_RING)}>
        {RELOAD_LABEL[kind]}
      </Button>
    </div>
  );
}

function LoadingFallback({ kind, name, className }: { kind: BoundaryKind; name: string; className?: string }) {
  return (
    <p
      data-slot="boundary-loading"
      data-kind={kind}
      className={cn("bg-surface-1 p-3 text-sm text-fg-tertiary", kind === "workspace" && "min-h-full p-6", className)}
    >
      {`Loading ${name}…`}
    </p>
  );
}

interface InnerProps extends BoundaryProps {
  kind: BoundaryKind;
}

interface InnerState {
  failed: boolean;
  error: unknown;
  attempt: number;
}

class InstrumentBoundary extends Component<InnerProps, InnerState> {
  state: InnerState = { failed: false, error: null, attempt: 0 };

  static getDerivedStateFromError(error: unknown): Partial<InnerState> {
    return { failed: true, error };
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    this.props.onError?.(error, info);
  }

  private reload = () => {
    this.setState((s) => ({ failed: false, error: null, attempt: s.attempt + 1 }));
  };

  render() {
    const { kind, name, children, className } = this.props;
    if (this.state.failed) {
      return <ErrorFallback kind={kind} name={name} error={this.state.error} onReload={this.reload} className={className} />;
    }
    return (
      // A new key on reload remounts the subtree, so it starts from fresh state.
      <Fragment key={this.state.attempt}>
        <Suspense fallback={<LoadingFallback kind={kind} name={name} className={className} />}>{children}</Suspense>
      </Fragment>
    );
  }
}

/** Wraps one workspace (Observe, Equipment, …). Its fallback fills the workspace area. */
export function WorkspaceBoundary(props: BoundaryProps) {
  return <InstrumentBoundary {...props} kind="workspace" />;
}

/** Wraps one pane inside a workspace (viewer, a chart, the inspector). */
export function PaneBoundary(props: BoundaryProps) {
  return <InstrumentBoundary {...props} kind="pane" />;
}
