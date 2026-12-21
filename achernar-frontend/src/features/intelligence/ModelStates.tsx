import type { CocStatus } from "@/api/coc";
import { Pane } from "@/components/instrument/Pane";
import { StatusChip } from "@/components/instrument/StatusChip";
import { mapCocStatus } from "@/lib/status/mapCoc";
import type { SharedObservation } from "@/lib/telemetry/visionObservation";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

const COC_MODELS = [
  { id: "teacher", name: "COC · Teacher assisted" },
  { id: "human", name: "COC · Human only" },
] as const;

export function ModelStates({
  coc,
  observation,
  error,
}: {
  coc: CocStatus | undefined;
  observation: SharedObservation | null;
  error: string | undefined;
}) {
  return (
    <Pane title="Model states" id="models" bodyClassName="grid min-w-0 gap-2 p-2">
      {coc ? (
        <StatusChip {...mapCocStatus(coc)} />
      ) : error ? (
        <StatusChip level="unknown" label="COC status unavailable" detail={error} />
      ) : null}
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Model</TableHead>
            <TableHead>Lifecycle</TableHead>
            <TableHead>Installation</TableHead>
            <TableHead>Runtime qualification</TableHead>
            <TableHead>Activation</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {COC_MODELS.map(({ id, name }) => {
            const model = coc?.models.find((model) => model.id === id);
            const installation = !model
              ? "—"
              : model.loaded
                ? "Present"
                : model.error
                  ? `Error · ${model.error}`
                  : "Unavailable";
            const active = model?.loaded && coc?.model === id;
            return (
              <TableRow key={id}>
                <TableCell className="whitespace-normal font-medium">{name}</TableCell>
                <TableCell className="whitespace-normal">
                  {coc?.shadow_only === true ? "Shadow (research)" : "—"}
                </TableCell>
                <TableCell className="max-w-72 whitespace-normal wrap-anywhere">
                  {installation}
                  {model?.loaded && model.model_sha256 && (
                    <details className="font-mono text-xs">
                      <summary className="cursor-pointer">SHA-256 {model.model_sha256.slice(0, 12)}…</summary>
                      <p>{model.model_sha256}</p>
                    </details>
                  )}
                </TableCell>
                <TableCell className="whitespace-normal">
                  {coc?.runtime_eligible === false ? "Not eligible" : "—"}
                </TableCell>
                <TableCell className="whitespace-normal">
                  {!model ? "—" : active && coc?.enabled ? "Inference enabled" : "Inference disabled"}
                </TableCell>
              </TableRow>
            );
          })}
          <TableRow>
            <TableCell className="font-medium">FQE</TableCell>
            <TableCell>—</TableCell>
            <TableCell className="whitespace-normal">{observation?.fqeModelVersion ?? "—"}</TableCell>
            <TableCell>—</TableCell>
            <TableCell>—</TableCell>
          </TableRow>
        </TableBody>
      </Table>
      <p className="text-sm text-fg-secondary">
        The daemon reports FQE version with live observations. The bundled reference weights serve as a test fixture, as
        documented in v6 §1.1.
      </p>
    </Pane>
  );
}
