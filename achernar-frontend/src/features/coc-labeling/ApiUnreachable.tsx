/** Shown when the local review API cannot be reached: what failed and how to start it. */
import { Button } from "./controls";
import { startCommand } from "./config";

export function ApiUnreachable({ base, detail, onRetry, retrying }: {
  base: string; detail: string; onRetry: () => void; retrying: boolean;
}) {
  return (
    <section role="alert" className="mx-auto mt-[12vh] flex max-w-2xl flex-col gap-3 border border-border bg-surface-1 p-4">
      <h2 className="text-lg font-semibold text-fg">Review API not reachable</h2>
      <p className="text-fg-secondary">
        This page reads and writes the review packet through a local server at{" "}
        <span className="font-mono text-fg">{base}</span>. It did not answer.
      </p>
      <p className="font-mono text-sm break-words text-fg-tertiary">{detail}</p>
      <p className="text-fg-secondary">Start it from the repository root, with the COC Python environment (numpy and Pillow):</p>
      <pre className="border border-border bg-background p-2 font-mono text-sm break-all whitespace-pre-wrap text-fg select-all">
        {startCommand(base)}
      </pre>
      <p className="text-sm text-fg-tertiary">
        Set <span className="font-mono">VITE_COC_REVIEW_URL</span> to use another address. The server binds 127.0.0.1 only.
      </p>
      <div>
        <Button variant="primary" onClick={onRetry} disabled={retrying}>{retrying ? "Trying…" : "Retry"}</Button>
      </div>
    </section>
  );
}
