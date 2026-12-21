import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCommandStore, isTerminal } from "@/lib/commands/lifecycle";
import { isTauriRuntime } from "@/lib/runtime";
import { refetchStatus, useStatusStore } from "@/lib/telemetry/statusStore";
import { Button } from "@/components/ui/button";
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
import { StatusChip } from "@/components/instrument/StatusChip";
import { Facts } from "./Facts";

interface DaemonStatus {
  running: boolean;
  managed: boolean;
  pid: number | null;
  url: string;
  detail: string;
}

type DesktopCommand = "daemon_status" | "restart_daemon" | "stop_daemon";
type ProcessAction = Exclude<DesktopCommand, "daemon_status">;
const QUERY_KEY = ["desktop", "daemon-status"] as const;
const ACTION_LABEL: Record<ProcessAction, string> = {
  restart_daemon: "Restart daemon",
  stop_daemon: "Stop daemon",
};

async function run(command: DesktopCommand): Promise<DaemonStatus> {
  if (!isTauriRuntime()) throw new Error("The desktop daemon is available in the Tauri app.");
  const { invoke, isTauri } = await import("@tauri-apps/api/core");
  if (!isTauri()) throw new Error("Desktop daemon control is unavailable in this WebView.");
  try {
    return await invoke<DaemonStatus>(command);
  } catch (error) {
    throw new Error(
      typeof error === "string" ? error : error instanceof Error ? error.message : "Desktop command failed",
      { cause: error },
    );
  }
}

export default function DesktopDaemon() {
  const [confirm, setConfirm] = useState<ProcessAction | null>(null);
  const client = useQueryClient();
  const status = useQuery({
    queryKey: QUERY_KEY,
    queryFn: () => run("daemon_status"),
    staleTime: 1000,
    retry: false,
  });
  const action = useMutation({
    mutationFn: run,
    onSuccess: (report) => {
      client.setQueryData(QUERY_KEY, report);
      void refetchStatus();
    },
  });
  const commanding = useCommandStore((state) => Object.values(state.records).some((entry) => !isTerminal(entry.state)));
  const observing = useStatusStore((state) => {
    const data = state.data;
    return !!(
      data?.camera?.streaming ||
      data?.camera?.exposing ||
      data?.busy?.exposing ||
      data?.busy?.autofocus ||
      data?.busy?.centering ||
      data?.mount?.slewing ||
      data?.focuser?.moving
    );
  });
  const report = status.data;
  const guard =
    !report || status.isError || status.isFetching
      ? "Check the managed daemon status before changing it."
      : report.running && !report.managed
        ? "The running daemon is managed outside this app."
        : commanding || observing
          ? "Finish the active camera, mount or focus operation first."
          : null;
  const busy = action.isPending;
  return (
    <div className="grid gap-2">
      {report && (
        <>
          <StatusChip level={report.running ? "normal" : "off"} label={report.running ? "Running" : "Stopped"} />
          <Facts
            items={{ Managed: report.managed ? "Yes" : "No", PID: report.pid, URL: report.url, Detail: report.detail }}
          />
        </>
      )}
      {status.isPending && <p>Reading the desktop daemon status…</p>}
      {status.isError && <p className="wrap-anywhere">{status.error.message}</p>}
      {action.isError && (
        <p role="alert" className="wrap-anywhere">
          {action.error.message}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        <Button variant="outline" disabled={status.isFetching || busy} onClick={() => void status.refetch()}>
          Refresh daemon status
        </Button>
        <Button variant="outline" disabled={!!guard || busy} onClick={() => setConfirm("restart_daemon")}>
          Restart daemon
        </Button>
        <Button
          variant="destructive"
          disabled={!!guard || !report?.managed || busy}
          onClick={() => setConfirm("stop_daemon")}
        >
          Stop daemon
        </Button>
      </div>
      {guard && <p className="text-sm text-fg-secondary">{guard}</p>}
      {busy && <p role="status">{action.variables === "restart_daemon" ? "Restarting…" : "Stopping…"}</p>}
      <AlertDialog
        open={confirm !== null}
        onOpenChange={(open) => {
          if (!open) setConfirm(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{confirm ? ACTION_LABEL[confirm] : "Manage desktop daemon"}</AlertDialogTitle>
            <AlertDialogDescription>
              {confirm === "restart_daemon"
                ? "Restarting the desktop daemon disconnects the rig and interrupts preview and telemetry."
                : "Stopping the daemon disconnects the rig. Check the equipment before stopping."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={!!guard || busy}
              onClick={() => {
                if (confirm && !guard && !busy) action.mutate(confirm);
              }}
            >
              {confirm ? ACTION_LABEL[confirm] : "Confirm"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
