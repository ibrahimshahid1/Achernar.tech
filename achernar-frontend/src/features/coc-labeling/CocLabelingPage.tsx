/**
 * /label/coc: human labelling of the COC R50 review packet.
 *
 * Input-first and blinded: the page loads only the native preview and the
 * reviewer's own mask and region from ml/coc/review_server.py. It never loads
 * model predictions or earlier labels and never paints a label by itself.
 * Sealing and rejecting go through local_data on the server.
 */
import { memo, useCallback, useEffect, useMemo, useReducer, useRef, useState, useSyncExternalStore } from "react";
import { Maximize, Redo2, Undo2, ZoomIn, ZoomOut } from "lucide-react";
import {
  createReviewApi, errorMessage, ReviewApiError, type Attestation, type SampleSummary, type SamplesResponse,
  type VerifyResult,
} from "./api";
import { ApiUnreachable } from "./ApiUnreachable";
import { REVIEW_API_BASE } from "./config";
import { Button, ErrorText, Key } from "./controls";
import { LabelEditor, type EditOutcome } from "./editor";
import { LabelCanvas, type CanvasHandle } from "./LabelCanvas";
import { ReviewActions, SavePanel, type SaveState } from "./ReviewActions";
import { SampleList } from "./SampleList";
import { countStates, nextRemaining, shortIndex } from "./sampleStatus";
import { Status } from "./StatusGlyph";
import { ToolPanel } from "./ToolPanel";
import { INITIAL_TOOLS, keyCommand, paintBlockReason, toolReducer, type Command } from "./tools";
import { formatZoom } from "./view";

interface OpenSample {
  id: string;
  image: ImageBitmap;
  editor: LabelEditor;
}

const MemoSampleList = memo(SampleList);
const NO_SUBSCRIPTION = () => () => {};

function useEditorVersion(editor: LabelEditor | null): number {
  return useSyncExternalStore(editor ? editor.subscribe : NO_SUBSCRIPTION, editor ? editor.getVersion : () => -1);
}

function asApiError(error: unknown): ReviewApiError {
  return error instanceof ReviewApiError ? error : new ReviewApiError("invalid", errorMessage(error));
}

function isFormTarget(target: EventTarget | null): boolean {
  return target instanceof HTMLElement
    && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
}

export default function CocLabelingPage() {
  const api = useMemo(() => createReviewApi(REVIEW_API_BASE), []);
  const [listing, setListing] = useState<SamplesResponse | null>(null);
  const [listError, setListError] = useState<ReviewApiError | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [open, setOpen] = useState<OpenSample | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  const [openError, setOpenError] = useState<string | null>(null);
  const [tools, dispatch] = useReducer(toolReducer, INITIAL_TOOLS);
  const [zoom, setZoom] = useState<number | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<SaveState>({ kind: "idle" });
  const [pendingSwitch, setPendingSwitch] = useState<string | null>(null);
  const [polygonPoints, setPolygonPoints] = useState(0);
  const [verify, setVerify] = useState<VerifyResult | { running: true } | { failed: string } | null>(null);
  const canvasRef = useRef<CanvasHandle>(null);
  const openToken = useRef(0);

  const editor = open?.editor ?? null;
  useEditorVersion(editor);
  const stats = editor ? editor.stats() : null;
  const dirty = editor ? editor.isDirty : false;
  const summary = listing?.samples.find((s) => s.sample_id === open?.id) ?? null;
  const readOnly = !open || summary?.review.approved === true;
  const blockReason = paintBlockReason(tools.paint, { loaded: !!open, sealed: readOnly && !!open,
    regionPixels: stats?.regionPixels ?? 0 });
  const saveBlocked = stats && stats.outside > 0
    ? "Labels lie outside the usable-sky region. Set them to unknown or extend the region before saving." : null;

  const refreshList = useCallback(async (): Promise<SamplesResponse | null> => {
    try {
      const data = await api.listSamples();
      setListing(data);
      setListError(null);
      return data;
    } catch (error) {
      setListError(asApiError(error));
      return null;
    }
  }, [api]);

  const replaceSummary = useCallback((next: SampleSummary) => {
    setListing((prev) => prev && { ...prev, samples: prev.samples.map((s) => (s.sample_id === next.sample_id ? next : s)) });
  }, []);

  const openSample = useCallback(async (id: string, samples: SampleSummary[]) => {
    const record = samples.find((s) => s.sample_id === id);
    if (!record) return;
    const token = ++openToken.current;
    setSelectedId(id);
    setOpening(id);
    setOpenError(null);
    setNotice(null);
    setPendingSwitch(null);
    setSaveState({ kind: "idle" });
    try {
      const { width, height } = record;
      const [blob, mask, region] = await Promise.all([
        api.image(id), api.layer(id, "mask", width, height), api.layer(id, "region", width, height)]);
      const image = await createImageBitmap(blob);
      if (image.width !== width || image.height !== height) {
        throw new Error(`The preview decoded at ${image.width}x${image.height}; the record's native size is ${width}x${height}`);
      }
      if (token !== openToken.current) return;
      setOpen({ id, image, editor: new LabelEditor(width, height, mask, region) });
    } catch (error) {
      if (token !== openToken.current) return;
      setOpen(null);
      setOpenError(errorMessage(error));
      if (error instanceof ReviewApiError && error.kind === "unreachable") setListError(error);
    } finally {
      if (token === openToken.current) setOpening(null);
    }
  }, [api]);

  // First load: the list, then the first remaining sample.
  useEffect(() => {
    let cancelled = false;
    api.listSamples().then((data) => {
      if (cancelled) return;
      setListing(data);
      setListError(null);
      if (data.samples.length) void openSample(nextRemaining(data.samples, null) ?? data.samples[0].sample_id, data.samples);
    }, (error: unknown) => {
      if (!cancelled) setListError(asApiError(error));
    });
    return () => {
      cancelled = true;
    };
  }, [api, openSample]);

  const retry = async () => {
    setRetrying(true);
    const data = await refreshList();
    setRetrying(false);
    if (data?.samples.length && !open) {
      void openSample(selectedId ?? nextRemaining(data.samples, null) ?? data.samples[0].sample_id, data.samples);
    }
  };

  const save = useCallback(async (): Promise<boolean> => {
    if (!open || readOnly) return false;
    const current = open.editor;
    if (current.stats().outside > 0) {
      setSaveState({ kind: "error", message: "Labels lie outside the usable-sky region; nothing was sent." });
      return false;
    }
    const snapshot = current.snapshot();
    setSaveState({ kind: "saving" });
    try {
      const next = await api.saveLabels(open.id, current.width, current.height, snapshot.mask, snapshot.region);
      current.markSaved(snapshot.stateId);
      replaceSummary(next);
      setSaveState({ kind: "saved" });
      return true;
    } catch (error) {
      setSaveState({ kind: "error", message: errorMessage(error) });
      if (error instanceof ReviewApiError && error.kind === "unreachable") void refreshList();
      return false;
    }
  }, [api, open, readOnly, replaceSummary, refreshList]);

  const requestOpen = useCallback((id: string) => {
    if (!listing || id === open?.id) return;
    if (open && open.editor.isDirty && !readOnly) setPendingSwitch(id);
    else void openSample(id, listing.samples);
  }, [listing, open, readOnly, openSample]);

  /** Seal and reject errors go back to the form verbatim; the list is refreshed either way. */
  const refreshAfter = async <T,>(request: Promise<T>): Promise<T> => {
    try {
      return await request;
    } catch (error) {
      void refreshList();
      throw error;
    }
  };

  const seal = async (attestation: Attestation) => {
    if (!open) return;
    replaceSummary(await refreshAfter(api.seal(open.id, attestation)));
    setNotice(`Sealed ${shortIndex(open.id)}.`);
    void refreshList();
  };

  const reject = async (attestation: Attestation, reason: string) => {
    if (!open) return;
    const next = await refreshAfter(api.reject(open.id, attestation, reason));
    replaceSummary(next);
    const data = await refreshList();
    await openSample(open.id, data?.samples ?? listing?.samples ?? []);
    setNotice(`Rejected ${shortIndex(open.id)}; its mask is all unknown and its region empty.`);
  };

  const onEdit = useCallback((outcome: EditOutcome) => {
    if (outcome.blocked > 0) {
      setNotice("Part of that edit lies outside the usable-sky region and was not labelled. Class labels only go inside the region.");
    } else if (outcome.changed) {
      setNotice(null);
    }
    if (outcome.changed) setSaveState((s) => (s.kind === "saving" ? s : { kind: "idle" }));
  }, []);

  const runCommand = (command: Command) => {
    switch (command.type) {
      case "undo":
      case "redo": {
        if (!editor || readOnly) return;
        const step = command.type === "undo" ? editor.undo() : editor.redo();
        setNotice(step ? `${command.type === "undo" ? "Undid" : "Redid"}: ${step.label}` : null);
        return;
      }
      case "save": void save(); return;
      case "fit": canvasRef.current?.fit(); return;
      case "actual": canvasRef.current?.actual(); return;
      case "zoom": canvasRef.current?.zoomStep(command.direction); return;
      case "polygonClose": canvasRef.current?.closePolygon(); return;
      case "polygonCancel": canvasRef.current?.cancelPolygon(); return;
      case "polygonBack": canvasRef.current?.removeLastPoint(); return;
      default: dispatch(command);
    }
  };
  const runCommandRef = useRef(runCommand);
  useEffect(() => {
    runCommandRef.current = runCommand;
  });

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isFormTarget(event.target)) return;
      const command = keyCommand(event);
      if (!command) return;
      const onButton = event.target instanceof HTMLElement && event.target.tagName === "BUTTON";
      if (onButton && event.key === "Enter") return;
      event.preventDefault();
      runCommandRef.current(command);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  const runVerify = async () => {
    setVerify({ running: true });
    try {
      setVerify(await api.verify());
    } catch (error) {
      setVerify({ failed: errorMessage(error) });
    }
  };

  const counts = listing ? countStates(listing.samples) : null;
  const unreachable = listError?.kind === "unreachable";

  return (
    <div className="flex h-dvh flex-col bg-background text-base text-fg">
      <header className="flex min-h-11 shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-border bg-surface-1 px-3 py-1 md:flex-nowrap">
        <h1 className="text-lg font-semibold whitespace-nowrap">COC labelling</h1>
        <span className="order-last min-w-0 truncate text-sm text-fg-secondary md:order-none">
          R50 review packet · input-only: no model predictions or earlier labels are loaded, and nothing is painted for you
        </span>
        {counts && (
          <span className="ms-auto flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-fg-secondary md:shrink-0">
            <Status kind="normal">Sealed {counts.reviewed}</Status>
            <Status kind="rejected">Rejected {counts.rejected}</Status>
            <Status kind="off">Remaining {counts.remaining}</Status>
            <Button onClick={() => void runVerify()} disabled={!!verify && "running" in verify}>Run local_data verify</Button>
          </span>
        )}
      </header>
      {listing && (
        <div className="flex h-6 shrink-0 items-center gap-2 border-b border-border bg-surface-1 px-3 text-sm text-fg-tertiary">
          <span>Packet</span>
          <span className="truncate font-mono text-fg-secondary">{listing.packet.root}</span>
          <span>via</span>
          <span className="font-mono text-fg-secondary">{api.base}</span>
        </div>
      )}
      {verify && !("running" in verify) && (
        <div className="shrink-0 border-b border-border bg-surface-1 px-3 py-1.5 text-sm">
          {"failed" in verify ? <ErrorText label="Verify request failed" message={verify.failed} />
            : verify.ok ? <Status kind="normal">local_data verify passed: {verify.records} records, human adjudication verified</Status>
            : <ErrorText label="local_data verify refused the packet (every record must be sealed or rejected)" message={verify.error} />}
        </div>
      )}

      {unreachable && <ApiUnreachable base={api.base} detail={listError.message} onRetry={() => void retry()} retrying={retrying} />}
      {listError && !unreachable && (
        <div className="mx-auto mt-[12vh] flex max-w-2xl flex-col gap-3">
          <ErrorText label="The review API refused to list the packet" message={listError.message} />
          <div><Button onClick={() => void retry()} disabled={retrying}>Retry</Button></div>
        </div>
      )}
      {!listError && !listing && <p className="p-4 text-fg-secondary">Loading the review packet from {api.base}…</p>}

      {listing && !listError && (
        <div className="grid min-h-0 flex-1 grid-cols-1 grid-rows-[minmax(6rem,20dvh)_minmax(17rem,1fr)_minmax(9rem,30dvh)] overflow-y-auto md:grid-cols-[minmax(10rem,18%)_minmax(0,1fr)_minmax(13rem,28%)] md:grid-rows-[minmax(0,1fr)] md:overflow-hidden min-[1000px]:grid-cols-[224px_minmax(0,1fr)_320px]">
          <MemoSampleList samples={listing.samples} selectedId={selectedId} dirtyId={dirty ? open?.id ?? null : null}
            onSelect={requestOpen} />

          <main className="flex min-h-0 min-w-0 flex-col">
            <div className="flex min-h-9 shrink-0 flex-wrap items-center gap-1 border-b border-border bg-surface-1 px-2 py-1 min-[1000px]:h-9 min-[1000px]:flex-nowrap min-[1000px]:py-0">
              <Button variant="quiet" onClick={() => runCommand({ type: "undo" })} disabled={readOnly || !editor?.canUndo}>
                <Undo2 aria-hidden className="size-4" strokeWidth={1.5} />Undo
              </Button>
              <Button variant="quiet" onClick={() => runCommand({ type: "redo" })} disabled={readOnly || !editor?.canRedo}>
                <Redo2 aria-hidden className="size-4" strokeWidth={1.5} />Redo
              </Button>
              <span aria-hidden className="mx-1 h-5 w-px bg-border" />
              <Button variant="quiet" onClick={() => canvasRef.current?.fit()} disabled={!open}>
                <Maximize aria-hidden className="size-4" strokeWidth={1.5} />Fit <Key>F</Key>
              </Button>
              <Button variant="quiet" onClick={() => canvasRef.current?.actual()} disabled={!open}>100% (1:1) <Key>1</Key></Button>
              <Button variant="quiet" onClick={() => canvasRef.current?.zoomStep(-1)} disabled={!open} aria-label="Zoom out">
                <ZoomOut aria-hidden className="size-4" strokeWidth={1.5} />
              </Button>
              <Button variant="quiet" onClick={() => canvasRef.current?.zoomStep(1)} disabled={!open} aria-label="Zoom in">
                <ZoomIn aria-hidden className="size-4" strokeWidth={1.5} />
              </Button>
              <span className="w-14 text-right font-mono text-sm text-fg-secondary">{open && zoom ? formatZoom(zoom) : "—"}</span>
              <span aria-hidden className="mx-1 h-5 w-px bg-border" />
              <label className="flex items-center gap-2 text-sm text-fg-secondary">
                Overlay
                <input type="range" min={0} max={100} value={Math.round(tools.opacity * 100)} className="w-28 accent-primary"
                  onChange={(e) => dispatch({ type: "opacity", value: Number(e.target.value) / 100 })} />
                <span className="w-10 font-mono">{Math.round(tools.opacity * 100)}%</span>
              </label>
              {summary && (
                <span className="ms-auto min-w-0 basis-full truncate text-sm text-fg-tertiary min-[1000px]:basis-auto">
                  <span className="font-mono text-fg-secondary">{summary.sample_id}</span> · {summary.filename} ·{" "}
                  {summary.width}×{summary.height} · {summary.focal_length_mm ?? "—"} mm · {summary.exposure_seconds ?? "—"} s · ISO {summary.iso ?? "—"}
                </span>
              )}
            </div>
            {pendingSwitch && open && (
              <div role="alert" className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border bg-tint-caution px-2 py-1.5 text-sm">
                <Status kind="caution">Unsaved changes on {shortIndex(open.id)}.</Status>
                <Button onClick={async () => { if (await save()) void openSample(pendingSwitch, listing.samples); }}>
                  Save and open {shortIndex(pendingSwitch)}
                </Button>
                <Button onClick={() => void openSample(pendingSwitch, listing.samples)}>Discard changes and open {shortIndex(pendingSwitch)}</Button>
                <Button variant="quiet" onClick={() => setPendingSwitch(null)}>Stay</Button>
              </div>
            )}
            {notice && (
              <div className="shrink-0 border-b border-border bg-surface-2 px-2 py-1 text-sm text-fg-secondary" role="status">{notice}</div>
            )}
            {open ? (
              <LabelCanvas ref={canvasRef} image={open.image} editor={open.editor} tools={tools} blockReason={blockReason}
                onEdit={onEdit} onBlocked={setNotice} onZoom={setZoom} onPolygonChange={setPolygonPoints} />
            ) : (
              <div className="flex flex-1 items-center justify-center bg-viewport p-4 text-well-fg-muted">
                {opening ? `Opening ${shortIndex(opening)}…` : openError ? null : "Choose a sample."}
              </div>
            )}
            {openError && <div className="p-2"><ErrorText label="Could not open the sample" message={openError} /></div>}
            {opening && open && <div className="shrink-0 px-2 py-1 text-sm text-fg-tertiary">Opening {shortIndex(opening)}…</div>}
          </main>

          <aside className="flex min-h-0 flex-col overflow-y-auto border-t border-border bg-surface-1 md:border-s md:border-t-0">
            <ToolPanel tools={tools} dispatch={dispatch} stats={stats} totalPixels={editor ? editor.width * editor.height : 0}
              readOnly={readOnly} blockReason={blockReason} polygonPoints={polygonPoints}
              onClosePolygon={() => canvasRef.current?.closePolygon()} onCancelPolygon={() => canvasRef.current?.cancelPolygon()}
              onClearOutside={() => editor && onEdit(editor.clearOutside())} />
            {open && summary && (
              <div className="flex flex-col gap-4 border-t border-border p-3">
                <SavePanel dirty={dirty} readOnly={readOnly} state={saveState} blockedReason={saveBlocked} onSave={() => void save()} />
                <ReviewActions key={`${summary.sample_id}:${summary.state}`} sample={summary} stats={stats} dirty={dirty}
                  onSeal={seal} onReject={reject} />
                {listing && nextRemaining(listing.samples, open.id) && (
                  <Button onClick={() => requestOpen(nextRemaining(listing.samples, open.id)!)}>
                    Next remaining sample
                  </Button>
                )}
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
