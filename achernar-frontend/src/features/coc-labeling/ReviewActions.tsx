/**
 * Save, seal and reject for the open sample. Sealing and rejecting go through
 * local_data.seal_review on the server: a named reviewer and both attestations
 * are required for either, and errors are shown exactly as returned.
 */
import { useState } from "react";
import type { Attestation, SampleSummary } from "./api";
import { errorMessage } from "./api";
import { Button, ErrorText, SectionTitle, TextArea, TextInput } from "./controls";
import type { LayerStats } from "./layers";
import { Status } from "./StatusGlyph";

const REVIEWER_KEY = "achernar.cocReview.reviewer";
const SAVE_KEY = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.userAgent) ? "⌘S" : "Ctrl+S";

function rememberedReviewer(): string {
  try {
    return localStorage.getItem(REVIEWER_KEY) ?? "";
  } catch {
    return "";
  }
}

function rememberReviewer(name: string): void {
  try {
    localStorage.setItem(REVIEWER_KEY, name);
  } catch {
    // Storage is a convenience only.
  }
}

export type SaveState = { kind: "idle" } | { kind: "saving" } | { kind: "saved" } | { kind: "error"; message: string };

interface SaveProps {
  dirty: boolean;
  readOnly: boolean;
  state: SaveState;
  blockedReason: string | null;
  onSave: () => void;
}

export function SavePanel({ dirty, readOnly, state, blockedReason, onSave }: SaveProps) {
  let status;
  if (readOnly) status = <Status kind="off">Sealed records are read-only</Status>;
  else if (state.kind === "saving") status = <Status kind="active">Saving…</Status>;
  else if (dirty) status = <Status kind="caution">Unsaved changes</Status>;
  else status = <Status kind="normal">Saved to the packet</Status>;
  return (
    <section className="flex flex-col gap-1.5">
      <SectionTitle>3 · Save</SectionTitle>
      <div className="flex items-center justify-between gap-2 text-sm text-fg-secondary">
        {status}
        <Button variant="primary" onClick={onSave} disabled={readOnly || !dirty || state.kind === "saving" || !!blockedReason}>
          Save <span className="font-mono text-sm">{SAVE_KEY}</span>
        </Button>
      </div>
      {blockedReason && !readOnly && dirty && <p className="text-sm text-status-caution">{blockedReason}</p>}
      {state.kind === "error" && <ErrorText label="Save refused" message={state.message} />}
    </section>
  );
}

interface ReviewProps {
  sample: SampleSummary;
  stats: LayerStats | null;
  dirty: boolean;
  onSeal: (attestation: Attestation) => Promise<void>;
  onReject: (attestation: Attestation, reason: string) => Promise<void>;
}

/** The two attestations, one checkbox each, in plain language. */
function Attestations({ value, onChange, disabled }: {
  value: { roi: boolean; blinded: boolean }; onChange: (next: { roi: boolean; blinded: boolean }) => void; disabled: boolean;
}) {
  return (
    <fieldset className="flex flex-col gap-2" disabled={disabled}>
      <label className="flex items-start gap-2 text-sm">
        <input type="checkbox" className="mt-0.5 size-4 shrink-0 accent-primary" checked={value.roi}
          onChange={(e) => onChange({ ...value, roi: e.target.checked })} />
        <span>
          <span className="font-semibold text-fg">The region is independent.</span>{" "}
          <span className="text-fg-secondary">
            I drew the usable-sky region myself from this image alone. It was not copied from a model output, an
            automatic mask or an earlier label. <span className="font-mono">(--attest-independent-roi)</span>
          </span>
        </span>
      </label>
      <label className="flex items-start gap-2 text-sm">
        <input type="checkbox" className="mt-0.5 size-4 shrink-0 accent-primary" checked={value.blinded}
          onChange={(e) => onChange({ ...value, blinded: e.target.checked })} />
        <span>
          <span className="font-semibold text-fg">The review was blinded.</span>{" "}
          <span className="text-fg-secondary">
            While reviewing this sample I did not look at any model prediction, probability map, overlay or earlier
            ordinal label for it. <span className="font-mono">(--attest-blinded)</span>
          </span>
        </span>
      </label>
    </fieldset>
  );
}

export function ReviewActions({ sample, stats, dirty, onSeal, onReject }: ReviewProps) {
  const [mode, setMode] = useState<"seal" | "reject" | null>(null);
  const [name, setName] = useState(rememberedReviewer);
  const [attest, setAttest] = useState({ roi: false, blinded: false });
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (sample.review.approved) {
    const rejected = sample.state === "rejected";
    return (
      <section className="flex flex-col gap-1.5">
        <SectionTitle>4 · Review</SectionTitle>
        <Status kind={sample.sealed_files_intact === false ? "caution" : rejected ? "rejected" : "normal"}>
          {rejected ? "Rejected" : "Sealed"} by {sample.review.reviewed_by ?? "—"}
        </Status>
        {rejected && <p className="text-sm text-fg-secondary">Reason: {sample.review.reason ?? "—"}</p>}
        {sample.sealed_files_intact === false && (
          <p className="text-sm text-status-caution">The mask or region file no longer matches the sealed hash; verify will fail.</p>
        )}
        <p className="text-sm text-fg-tertiary">
          To change it, reopen the record by setting review.approved=false in records.jsonl (HOW_TO_REVIEW.md), then
          reload this page.
        </p>
      </section>
    );
  }

  const checks = [
    { ok: (stats?.regionPixels ?? 0) > 0, label: "Usable-sky region drawn" },
    { ok: (stats?.labelled ?? 0) > 0, label: "At least one class label" },
    { ok: (stats?.outside ?? 1) === 0, label: "No labels outside the region" },
    { ok: !dirty, label: "All changes saved" },
  ];
  const ready = checks.every((c) => c.ok);
  const attested = !!name.trim() && attest.roi && attest.blinded;

  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
      rememberReviewer(name.trim());
      setMode(null);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };
  const attestation = (): Attestation => ({
    reviewed_by: name, attest_independent_roi: attest.roi, attest_blinded: attest.blinded,
  });
  const choose = (next: "seal" | "reject" | null) => {
    setMode(next);
    setAttest({ roi: false, blinded: false });
    setError(null);
  };

  return (
    <section className="flex flex-col gap-2">
      <SectionTitle>4 · Review</SectionTitle>
      {mode === null && (
        <div className="flex gap-1">
          <Button variant="primary" onClick={() => choose("seal")}>Seal…</Button>
          <Button onClick={() => choose("reject")}>Reject…</Button>
        </div>
      )}
      {mode !== null && (
        <form className="flex flex-col gap-2" onSubmit={(e) => {
          e.preventDefault();
          if (mode === "seal") void run(() => onSeal(attestation()));
          else void run(() => onReject(attestation(), reason));
        }}>
          <h3 className="text-md font-semibold text-fg">{mode === "seal" ? "Seal this sample" : "Reject this sample"}</h3>
          {mode === "seal" ? (
            <>
              <ul className="flex flex-col gap-0.5 text-sm text-fg-secondary">
                {checks.map((c) => <li key={c.label}><Status kind={c.ok ? "normal" : "caution"}>{c.label}</Status></li>)}
              </ul>
              <p className="text-sm text-fg-secondary">
                Sealing records your name, these two statements and the file hashes. It does not assign a training role,
                approve training or start it. The sample becomes read-only here.
              </p>
            </>
          ) : (
            <>
              <p className="text-sm text-status-caution">
                Rejecting replaces this sample's mask with all-unknown (255) and its region with empty (0).
                {(stats?.labelled ?? 0) + (stats?.regionPixels ?? 0) > 0 && " The labels and region drawn for it are discarded."}
              </p>
              <label className="flex flex-col gap-1 text-sm text-fg-secondary">
                Reason (required), for example "lens cap on" or "no usable sky"
                <TextArea value={reason} onChange={(e) => setReason(e.target.value)} disabled={busy} />
              </label>
              <p className="text-sm text-fg-tertiary">local_data requires both attestations for a rejection too.</p>
            </>
          )}
          <label className="flex flex-col gap-1 text-sm text-fg-secondary">
            Reviewer name
            <TextInput value={name} onChange={(e) => setName(e.target.value)} disabled={busy} autoComplete="name" />
          </label>
          <Attestations value={attest} onChange={setAttest} disabled={busy} />
          <div className="flex gap-1">
            <Button type="submit" variant="primary"
              disabled={busy || !attested || (mode === "seal" ? !ready : !reason.trim())}>
              {busy ? "Working…" : mode === "seal" ? "Seal sample" : "Reject sample"}
            </Button>
            <Button onClick={() => choose(null)} disabled={busy}>Cancel</Button>
          </div>
          {error && <ErrorText label={mode === "seal" ? "Seal refused" : "Reject refused"} message={error} />}
        </form>
      )}
    </section>
  );
}
