import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { achernarApi, type FocusRunResponse, type StartFocusRunRequest } from "@/api/achernar";
import { CommandButton, PanelHeader, StatusChip } from "@/components/instrument";
import { Button } from "@/components/ui/button";
import { canAbort, commandGate, type CapabilityContext } from "@/lib/capabilities";
import { runAction } from "@/lib/commands/runner";
import { formatClock, formatNumber, formatTimestamp } from "@/lib/format";
import { useNow } from "@/lib/telemetry/statusStore";
import { useCapabilityContext } from "@/lib/useCapabilityContext";
import { trustedPosition } from "./focusMoves";
import { FocusAcceptanceList } from "./FocusAcceptanceList";
import { isActiveFocusState, isTerminalFocusState, parseFocusHistory, previousFocusRun, type FocusRunSnapshot } from "./focusRunModel";
import { focusDaemonReachable, withFocusTimeout, useFocusRunStatus } from "./useFocusRunStatus";
import { VCurveChart } from "./VCurveChart";

const RADIUS = 3;
const STEP = 50;
const SWEEP: StartFocusRunRequest & Record<string, unknown> = {
  method: "classical",
  step_size: STEP,
  sweep_radius_points: RADIUS,
  sweep_pattern: "monotonic",
};

function sweepReadiness(ctx: CapabilityContext, position: number | null) {
  const f = ctx.status?.focuser;
  if (!f?.connected) return "No focuser connected";
  if (ctx.camera?.connected !== true) return "No camera connected";
  if (ctx.status?.camera?.driver_id !== "sim" || f.driver !== "sim")
    return "Autofocus needs a simulator camera and a simulator focuser.";
  if (position === null) return "Focuser position unknown";
  if (f.moving !== false || f.settling || f.temp_comp)
    return "The focuser must be idle with temperature compensation off.";
  if (ctx.camera.exposing || ctx.status?.busy?.exposing || ctx.status?.busy?.filter_changing)
    return "Wait for the current acquisition or filter change.";
  if (
    ctx.inFlight.some(
      (entry) => entry.target === "focuser" || entry.target === "camera" || entry.action === "filter_wheel.change",
    )
  ) {
    return "Wait for the previous equipment command.";
  }
  const low = position - RADIUS * STEP;
  const high = position + RADIUS * STEP;
  if (low < 0 || (f.max_range != null && high > f.max_range) || (f.max_increment != null && STEP > f.max_increment)) {
    return "Move to a position with room for the sweep within the focuser’s travel limits.";
  }
  return undefined;
}

function RunResult({ result, run }: { result: FocusRunResponse; run?: FocusRunSnapshot }) {
  return (
    <div className="grid gap-1 text-sm" data-slot="focus-run-result">
      <StatusChip level={result.state === "Converged" && result.verified !== false ? "normal" : "caution"} label={result.state} />
      <p className="font-mono">
        Best · {formatNumber(result.best_position)} steps · {run?.hfrSource === "fqe_prototype" ? "Fit HFR" : "HFR"}{" "}
        {formatNumber(result.best_hfr, { decimals: 2 })} px
      </p>
      <p>
        {formatNumber(result.samples_count)} samples
        {result.verified === true
          ? " · confirmed by a verification frame"
          : result.verified === false
            ? " · verification failed"
            : ""}
      </p>
      {result.warnings?.map((warning) => (
        <p key={warning}>{warning}</p>
      ))}
      {run?.failureReason && <p>{run.failureReason}</p>}
      {!run && <p className="text-fg-secondary">RB-2 evaluation requires sweep samples (planned).</p>}
    </div>
  );
}

function SweepHistory({ results, runs }: { results: FocusRunResponse[]; runs: FocusRunSnapshot[] }) {
  const [selected, setSelected] = useState<string | null>(null);
  if (!results.length) return null;
  const recent = results.slice(-10).reverse();
  return (
    <details className="grid gap-2 text-sm">
      <summary className="cursor-pointer">Sweep history · latest {recent.length}</summary>
      <ul className="grid gap-2 py-2">
        {recent.map((result) => {
          const run = runs.find((item) => item.run_id === result.run_id);
          const showing = run !== undefined && selected === result.run_id;
          return (
            <li key={result.run_id} className="grid gap-1 border-t border-border-subtle pt-1">
              {run && <p className="font-mono text-xs text-fg-secondary">{formatTimestamp(run.finishedAt ?? run.startedAt)}</p>}
              <RunResult result={result} run={run} />
              {!!run?.sweepPositions.length && (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  aria-pressed={showing}
                  className="justify-self-start"
                  onClick={() => setSelected(showing ? null : result.run_id)}
                >
                  {showing ? "Hide curve" : "View curve"}
                </Button>
              )}
              {showing && (
                <>
                  <VCurveChart run={run} previous={previousFocusRun(run, runs)} />
                  <FocusAcceptanceList run={run} />
                </>
              )}
            </li>
          );
        })}
      </ul>
    </details>
  );
}

export default function FocusRunCard() {
  const client = useQueryClient();
  const source = useCapabilityContext();
  const reachable = focusDaemonReachable();
  const ctx: CapabilityContext = {
    ...source,
    transport: reachable ? "direct" : null,
    commands: null, // Focus uses its own HTTP routes outside the relay registry.
    daemonHttpReachable: reachable,
  };
  const state = useFocusRunStatus();
  const [reviewAt, review] = useState<number | null>(null);
  const [completed, setCompleted] = useState<{ key: string; result: FocusRunResponse } | null>(null);
  const rigKey = state.rigKey;
  const run = state.run;
  const now = useNow();
  const position = ctx.status?.focuser ? trustedPosition(ctx.status.focuser) : null;
  const gate = commandGate(ctx, "focus.run");
  const historyRevision = run && isTerminalFocusState(run.state) ? run.revision : 0;
  const history = useQuery({
    queryKey: [...state.key, "history", historyRevision],
    queryFn: ({ signal }) => withFocusTimeout(signal, 2000, achernarApi.getFocusHistory),
    enabled: reachable && (state.phase === "ready" || Boolean(state.liveProtocol && !state.stale)),
    retry: false,
  });
  const knownRuns = state.relay ? state.relayHistory ?? [] : parseFocusHistory(history.data);
  const historyResults = state.relay ? knownRuns : history.data ?? [];
  const previous = run ? previousFocusRun(run, knownRuns) : undefined;
  const reason =
    state.relay
      ? "Autofocus controls need a direct connection to the daemon."
      : state.phase !== "ready"
        ? (state.reason ?? "Autofocus is running")
        : state.httpReady === false
          ? "Checking the direct autofocus HTTP route"
          : !gate.ok
            ? gate.reason
            : sweepReadiness(ctx, position);
  const reviewing = reviewAt !== null && reviewAt === position && !reason;
  const visibleResult = run && isTerminalFocusState(run.state)
    ? run
    : !run && completed?.key === rigKey && (!state.result?.run_id || completed.result.run_id === state.result.run_id)
      ? completed.result
      : state.result?.run_id
        ? state.result
        : null;

  return (
    <>
      <PanelHeader title="Autofocus" headingLevel={3} />
      <div className="grid gap-2 p-2" data-slot="focus-run-card">
        <p className="text-sm text-fg-secondary">
          Simulator camera and focuser only. Physical rigs require autofocus qualification.
        </p>
        <ul className="grid gap-1">
          <li>
            <StatusChip
              level={ctx.status?.focuser?.connected ? "normal" : "unknown"}
              label={
                ctx.status?.focuser?.connected
                  ? "Focuser connected"
                  : ctx.status
                    ? "No focuser connected"
                    : "Focuser state unknown"
              }
            />
          </li>
          <li>
            <StatusChip
              level={state.relay || reachable ? (state.phase === "ready" || state.phase === "running" ? "normal" : "unknown") : "unsupported"}
              label={
                state.relay
                  ? "Relay telemetry · read-only"
                  : !reachable
                    ? "Focus needs a direct HTTP connection to the daemon"
                    : state.phase === "ready" || state.phase === "running"
                      ? "Direct daemon HTTP"
                      : state.phase === "unconfigured"
                        ? "Status probe requires a focuser"
                        : (state.reason ?? "Checking direct daemon HTTP")
              }
            />
          </li>
        </ul>
        {state.relay && state.reason && <StatusChip level={state.stale ? "stale" : "unknown"} label={state.reason} />}
        {!state.relay && state.stale && <StatusChip level="stale" label="Last received sweep" />}
        {state.phase === "running" && (
          <StatusChip
            level="active"
            label={run?.abortRequested ? "Abort requested" : run && isActiveFocusState(run.state) ? run.state : "Running"}
            detail={state.startedAt != null ? formatClock(now - state.startedAt) : undefined}
          />
        )}
        {!reviewing && (
          <Button type="button" disabled={!!reason} onClick={() => review(position)} className="justify-self-start">
            Start autofocus
          </Button>
        )}
        {reason && reason !== state.reason && (state.phase !== "running" || state.relay) && (
          <p className="text-sm text-fg-secondary">{reason}</p>
        )}
        {reviewing && (
          <div className="grid gap-2 border border-border p-2 text-sm">
            <p>
              Sweep ±{RADIUS} points × {STEP} steps around {formatNumber(reviewAt)}. Takes several minutes.{" "}
              {state.liveProtocol ? "Measurements appear as the sweep progresses." : "The daemon returns the result when the sweep ends."}
            </p>
            <Button type="button" size="sm" variant="ghost" className="justify-self-start" onClick={() => review(null)}>
              Cancel
            </Button>
          </div>
        )}
        <CommandButton
          action="focus.run"
          label="Begin sweep"
          variant="outline"
          payload={SWEEP}
          capability={reviewing ? { ok: true } : { ok: false, reason: reason ?? "Review the sweep first." }}
          className={reviewing ? "" : "[&>div:first-child]:hidden"}
          run={(confirmed) => {
            const handle = runAction("focus.run", { payload: SWEEP, confirmed });
            if (handle.ok) {
              review(null);
              setCompleted(null);
            }
            return handle;
          }}
          onSettled={(record) => {
            const final = record.result as FocusRunResponse | null;
            if (final?.run_id && ["Converged", "Failed", "Aborted"].includes(final.state))
              setCompleted({ key: rigKey, result: final });
            void client.invalidateQueries({ queryKey: state.key });
          }}
        />
        <CommandButton
          action="focus.abort"
          label="Abort autofocus"
          variant="destructive"
          capability={canAbort(ctx, "autofocus")}
          onSettled={() => {
            void client.invalidateQueries({ queryKey: state.key, exact: true });
          }}
        />
        {(state.phase === "ready" || run) && visibleResult && <RunResult result={visibleResult} run={run} />}
        {run?.run_id && (
          <>
            <VCurveChart run={run} previous={previous} />
            <FocusAcceptanceList run={run} />
          </>
        )}
        <SweepHistory key={rigKey} results={historyResults} runs={knownRuns} />
      </div>
    </>
  );
}
