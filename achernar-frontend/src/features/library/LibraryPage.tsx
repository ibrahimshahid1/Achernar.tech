import { useCallback, useState } from "react";
import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Pane, PlannedNotice } from "@/components/instrument";
import { NO_DATA } from "@/lib/format";
import { useSessionCaptures } from "@/lib/captures/sessionCaptures";
import { PageScroll } from "@/shell/WorkspacePanes";
import {
  ArchiveError, directArchiveBase, nextCursor, readCapabilities, readFrames, readSessions, uniqueRows,
  type ArchiveFrame, type FrameScope,
} from "./archive";
import { archiveTime } from "./format";
import { FrameReview } from "./FrameReview";
import { FrameTable } from "./FrameTable";
import "./library.css";

const ALL_FRAMES: FrameScope = { scope: "all" };
const QUERY_ROOT = "library";

function LibraryUnavailable({ reason, retry }: { reason?: string; retry?: () => void }) {
  const count = useSessionCaptures((state) => state.captures.length);
  return (
    <PageScroll>
      <Pane title="Library" data-page="planned-workspace" data-workspace="library" data-library-state="unavailable">
        <div className="flex max-w-prose flex-col gap-3 p-4">
          <PlannedNotice feature="Library: sessions and frames" requires="the daemon to serve sessions and frames (backend ask 8)" />
          {reason ? <p role="status" className="text-sm text-fg-secondary">{reason}</p> : null}
          <p className="text-base text-fg-secondary">
            {count === 0 ? "No captures from this browser session yet. " : `${count} ${count === 1 ? "capture" : "captures"} from this browser session. `}
            They appear in <Link to="/observe?panel=capture">Observe › Capture</Link> and on <Link to="/overview">Overview</Link>.
          </p>
          {retry ? <Button variant="outline" className="self-start" onClick={retry}>Retry archive</Button> : null}
        </div>
      </Pane>
    </PageScroll>
  );
}

function scopeValue(scope: FrameScope) {
  return scope.scope === "session" ? `session:${scope.sessionId}` : scope.scope;
}

function unavailableReason(error: unknown) {
  if (error instanceof ArchiveError) {
    if (error.kind === "unsupported") return "The archive routes are unavailable on this daemon.";
    if (error.kind === "invalid") return "The daemon returned an invalid archive response.";
  }
  return "The direct archive could not be reached.";
}

function LibraryArchive({ base }: { base: string }) {
  const [scope, setScope] = useState<FrameScope>(ALL_FRAMES);
  const [selectedId, setSelectedId] = useState<string>();
  const [reference, setReference] = useState<ArchiveFrame | null>(null);
  const queryClient = useQueryClient();
  const caps = useQuery({
    queryKey: [QUERY_ROOT, base, "capabilities"],
    queryFn: ({ signal }) => readCapabilities(base, signal),
    retry: false,
    gcTime: 0,
    networkMode: "always",
  });
  const sessions = useInfiniteQuery({
    enabled: caps.isSuccess,
    queryKey: [QUERY_ROOT, base, "sessions"],
    initialPageParam: null as string | null,
    queryFn: ({ signal, pageParam }) => readSessions(base, pageParam, signal),
    getNextPageParam: (page, _pages, _last, cursors) => nextCursor(page, cursors),
    retry: false,
    gcTime: 0,
    networkMode: "always",
  });
  const frames = useInfiniteQuery({
    enabled: caps.isSuccess,
    queryKey: [QUERY_ROOT, base, "frames", scopeValue(scope)],
    initialPageParam: null as string | null,
    queryFn: ({ signal, pageParam }) => readFrames(base, scope, pageParam, signal),
    getNextPageParam: (page, _pages, _last, cursors) => nextCursor(page, cursors),
    retry: false,
    gcTime: 0,
    networkMode: "always",
  });
  const onSelect = useCallback((frame: ArchiveFrame) => setSelectedId(frame.id), []);

  function refresh() {
    setSelectedId(undefined);
    setReference(null);
    void queryClient.invalidateQueries({ queryKey: [QUERY_ROOT, base] });
  }

  function retry() {
    setScope(ALL_FRAMES);
    refresh();
  }

  if (caps.isError || sessions.isError || frames.isError) {
    return <LibraryUnavailable reason={unavailableReason(caps.error ?? sessions.error ?? frames.error)} retry={retry} />;
  }
  if (caps.isPending || sessions.isPending || frames.isPending) {
    return (
      <PageScroll>
        <Pane title="Library" data-workspace="library" data-library-state="loading">
          <p role="status" className="p-4 text-sm text-fg-secondary">Checking the daemon archive…</p>
        </Pane>
      </PageScroll>
    );
  }

  const sessionsList = uniqueRows(sessions.data?.pages ?? []);
  const frameRows = uniqueRows(frames.data?.pages ?? []);
  const current = frameRows.find((frame) => frame.id === selectedId) ?? null;
  const session = scope.scope === "session" ? sessionsList.find((item) => item.id === scope.sessionId) : undefined;
  return (
    <div
      className="h-full overflow-y-auto p-1 sm:p-3"
      data-workspace="library"
      data-library-state="ready"
    >
      <div className="mx-auto grid max-w-[100rem] min-w-0 gap-px border border-border bg-border">
        <Pane title="Archive sessions">
          <div className="grid gap-3 p-3">
            <div className="flex flex-wrap items-end gap-2">
              <div className="grid min-w-0 flex-1 basis-52 gap-1">
                <label htmlFor="library-scope" className="text-sm text-fg-secondary">Frame scope</label>
                <Select
                  value={scopeValue(scope)}
                  onValueChange={(value) => {
                    const chosen = sessionsList.find((row) => `session:${row.id}` === value);
                    setScope(chosen
                      ? { scope: "session", sessionId: chosen.id }
                      : { scope: value === "unassigned" ? "unassigned" : "all" });
                    setSelectedId(undefined);
                  }}
                >
                  <SelectTrigger id="library-scope" className="w-full min-w-0">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All frames</SelectItem>
                    <SelectItem value="unassigned">Unassigned frames</SelectItem>
                    {sessionsList.map((row) => (
                      <SelectItem key={row.id} value={`session:${row.id}`}>
                        {row.name ?? row.target ?? `Session · ${archiveTime(row.startedAt)}`}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              {sessions.hasNextPage ? (
                <Button variant="outline" disabled={sessions.isFetchingNextPage} onClick={() => void sessions.fetchNextPage()}>
                  Load more sessions
                </Button>
              ) : null}
              <Button variant="outline" onClick={refresh}>Refresh archive</Button>
            </div>
            {sessionsList.length === 0 ? (
              <p className="text-sm text-fg-secondary">No recorded sessions. Frames without a recorded session appear under Unassigned frames.</p>
            ) : null}
            {session ? (
              <p className="text-sm text-fg-secondary wrap-anywhere">
                {[
                  session.target,
                  session.startedAt ? `${archiveTime(session.startedAt)} UTC` : null,
                  session.endedAt ? `Ended ${archiveTime(session.endedAt)} UTC` : null,
                  session.status,
                  session.frameCount === null ? null : `${session.frameCount} ${session.frameCount === 1 ? "frame" : "frames"}`,
                ].filter(Boolean).join(" · ") || NO_DATA}
              </p>
            ) : null}
          </div>
        </Pane>
        <div className="grid min-w-0 gap-px lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <Pane title="Recorded frames">
            {frameRows.length > 0 ? (
              <FrameTable frames={frameRows} selectedId={selectedId} onSelect={onSelect} />
            ) : (
              <p className="p-3 text-sm text-fg-secondary">No recorded frames in this scope.</p>
            )}
            {frames.hasNextPage ? (
              <div className="border-t border-border p-2">
                <Button variant="outline" disabled={frames.isFetchingNextPage} onClick={() => void frames.fetchNextPage()}>
                  Load more frames
                </Button>
              </div>
            ) : null}
          </Pane>
          <FrameReview base={base} frame={current} reference={reference} onReference={setReference} />
        </div>
      </div>
    </div>
  );
}

export default function LibraryPage() {
  const base = directArchiveBase();
  return base ? <LibraryArchive key={base} base={base} /> : <LibraryUnavailable />;
}
