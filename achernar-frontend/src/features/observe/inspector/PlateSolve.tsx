import { useIsMutating, useMutation, useMutationState, useQuery, useQueryClient } from "@tanstack/react-query";
import { env } from "@/env";
import { HttpError, httpJson } from "@/api/http";
import { getHardwareTransport } from "@/lib/runtime";
import { telemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { Button } from "@/components/ui/button";

interface Coordinates {
  ra_deg: number | null;
  dec_deg: number | null;
  pixel_scale_arcsec: number | null;
}
interface SolverStatus {
  available: boolean;
  busy: boolean;
  solver: string;
  unavailable_reason?: string | null;
  last_solve?: (Coordinates & { frame_id: string | null; solved_at: string | null }) | null;
}
interface Attempt {
  frame_id: string;
  success: boolean;
  solution?: Coordinates | null;
  failure?: { detail: string } | null;
  record_error?: string;
}
const api = env.daemonApiBase + "/platesolve";
const solverKey = ["plate-solve", api];
const requestKey = ["solve-capture", api];

// Solves read archived FITS data over direct HTTP. Never POST over the relay,
// auto-retry an expensive solve or show another exposure's coordinates.
export function PlateSolve({ allowRequest = false }: { allowRequest?: boolean }) {
  const client = useQueryClient();
  const id = useSessionCaptures((s) => s.captures[0]?.id);
  const linked = useStatusStore((s) => !!s.data);
  const direct = !!telemetrySocketUrl({
    pageUrl: window.location.href,
    configuredUrl: api,
    directDaemon: getHardwareTransport() === "daemon" || env.enableBrowserDirectDaemon,
  });
  const status = useQuery({
    queryKey: solverKey,
    enabled: direct && linked,
    retry: false,
    refetchInterval: 10000,
    queryFn: ({ signal }) => httpJson<SolverStatus>(api + "/status", { signal }),
  });
  const pending = useIsMutating({ mutationKey: requestKey }) > 0;
  const attempts = useMutationState({ filters: { mutationKey: [...requestKey, id] }, select: (m) => m.state });
  const latest = attempts.at(-1);
  const solve = useMutation({
    mutationKey: [...requestKey, id],
    retry: false,
    mutationFn: (frame_id: string) => httpJson<Attempt>(api + "/solve", { method: "POST", body: { frame_id } }),
    onSettled: () => client.invalidateQueries({ queryKey: solverKey }),
  });
  const data = status.data;
  const result = latest?.data as Attempt | undefined;
  const attempt = result && result.frame_id === id ? result : null;
  const saved = id && data?.last_solve?.frame_id === id ? data.last_solve : null;
  const solution = attempt?.success ? attempt.solution : saved;
  const reason = !direct
    ? "Requires direct daemon access"
    : !linked
      ? "No daemon link"
      : status.error instanceof HttpError && status.error.status === 404
        ? "Plate solving is not in this daemon build"
        : status.isError
          ? "Solver status unavailable"
          : !data
            ? "Checking solver…"
            : !data.available
              ? data.unavailable_reason || "Solver unavailable"
              : null;
  return (
    <div className="grid gap-1 p-2 text-sm wrap-anywhere" data-slot="plate-solve">
      <strong>Plate solve</strong>
      {reason ? (
        <p className="text-fg-secondary">{reason}</p>
      ) : (
        <>
          <p className="text-fg-secondary">
            {data?.solver} · {pending || data?.busy ? "Solving…" : "Available"}
          </p>
          {!id ? (
            <p>No capture this session</p>
          ) : (
            <>
              <p className="font-mono text-xs">Frame {id}</p>
              {latest?.error ? (
                <p role="alert">{latest.error.message}</p>
              ) : result && !attempt ? (
                <p>Result belongs to another frame</p>
              ) : attempt && !attempt.success ? (
                <p>Unsolved · {attempt.failure?.detail ?? "No match"}</p>
              ) : solution && solution.ra_deg != null && solution.dec_deg != null ? (
                <>
                  <p className="font-mono">
                    J2000 · RA {solution.ra_deg.toFixed(5)}° · Dec {solution.dec_deg.toFixed(5)}°
                  </p>
                  {solution.pixel_scale_arcsec != null && <p>{solution.pixel_scale_arcsec.toFixed(3)}″/px</p>}
                  {saved?.solved_at && !attempt && <time>{saved.solved_at}</time>}
                </>
              ) : (
                !pending && !data?.busy && <p>No matching solve reported</p>
              )}
              {attempt?.record_error && <p>Archive error · {attempt.record_error}</p>}
              {allowRequest && (
                <Button variant="outline" size="sm" disabled={pending || data?.busy} onClick={() => solve.mutate(id)}>
                  Solve this capture
                </Button>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
