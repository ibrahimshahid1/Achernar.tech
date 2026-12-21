import { useQuery } from "@tanstack/react-query";
import {
  achernarApi,
  commandRegistry,
  usesDjangoRelay,
  type DriverCapability,
  type DriverCapabilityReport,
} from "@/api/achernar";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Facts } from "./Facts";

const DRIVER_KINDS = [
  "camera",
  "mount",
  "focuser",
  "filter_wheel",
  "guider",
  "weather",
  "safety_monitor",
  "rotator",
  "cover_calibrator",
  "switch",
  "dome",
] as const satisfies ReadonlyArray<keyof DriverCapabilityReport>;

const yesNo = (value: boolean | undefined) => (value === undefined ? "—" : value ? "Yes" : "No");

function DriverTable({ drivers }: { drivers: DriverCapabilityReport }) {
  const rows: { kind: string; driver: DriverCapability }[] = DRIVER_KINDS.flatMap((kind) =>
    (drivers[kind] ?? []).map((driver) => ({ kind, driver })),
  );
  if (!rows.length) return <p className="text-sm text-fg-secondary">The daemon returned no driver rows.</p>;
  return (
    <Table aria-label="Daemon drivers">
      <TableHeader>
        <TableRow>
          <TableHead>Device</TableHead>
          <TableHead>ID</TableHead>
          <TableHead>Label</TableHead>
          <TableHead>Compiled</TableHead>
          <TableHead>Enabled</TableHead>
          <TableHead>Reason</TableHead>
          <TableHead>Option hint</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map(({ kind, driver }) => (
          <TableRow key={`${kind}:${driver.id}`}>
            <TableCell>{kind.replaceAll("_", " ")}</TableCell>
            <TableCell className="font-mono">{driver.id}</TableCell>
            <TableCell>{driver.label}</TableCell>
            <TableCell>{yesNo(driver.compiled)}</TableCell>
            <TableCell>{yesNo(driver.enabled)}</TableCell>
            <TableCell className="whitespace-normal">{driver.reason ?? "—"}</TableCell>
            <TableCell className="whitespace-normal">{driver.option_hint ?? "—"}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export function DaemonDiagnostics({ directAllowed, rigScope }: { directAllowed: boolean; rigScope: string }) {
  const drivers = useQuery({
    queryKey: ["diagnostics", "drivers", usesDjangoRelay(), rigScope],
    queryFn: achernarApi.getDriverCapabilities,
    staleTime: 60_000,
    retry: false,
  });
  const registry = useQuery({
    queryKey: ["daemon", "commands"],
    queryFn: commandRegistry,
    enabled: directAllowed,
    staleTime: Infinity,
    retry: false,
  });
  return (
    <div className="grid min-w-0 gap-3">
      <Facts items={{ "Bridge version": drivers.data?.bridge_version }} />
      <details>
        <summary className="cursor-pointer py-1 font-semibold">Driver capabilities</summary>
        {drivers.isSuccess && <DriverTable drivers={drivers.data} />}
        {drivers.isPending && <p>Reading the driver report…</p>}
        {drivers.isError && (
          <div className="grid justify-items-start gap-1">
            <p className="text-fg-secondary wrap-anywhere">{drivers.error.message}</p>
            <Button variant="outline" size="sm" onClick={() => void drivers.refetch()}>
              Retry drivers
            </Button>
          </div>
        )}
      </details>
      <details>
        <summary className="cursor-pointer py-1 font-semibold">Command registry</summary>
        {!directAllowed ? (
          <p>Unsupported over the relay. The registry needs direct access to the selected daemon.</p>
        ) : registry.isPending ? (
          <p>Reading the daemon command registry…</p>
        ) : registry.isError ? (
          <div className="grid justify-items-start gap-1">
            <p className="text-fg-secondary wrap-anywhere">{registry.error.message}</p>
            <Button variant="outline" size="sm" onClick={() => void registry.refetch()}>
              Retry registry
            </Button>
          </div>
        ) : (
          <Table aria-label="Daemon command registry">
            <TableHeader>
              <TableRow>
                <TableHead>Name</TableHead>
                <TableHead>Method and path</TableHead>
                <TableHead>Description</TableHead>
                <TableHead>Relay allowed</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {[...registry.data.values()]
                .sort((a, b) => a.name.localeCompare(b.name))
                .map((command) => (
                  <TableRow key={command.name}>
                    <TableCell className="font-mono">{command.name}</TableCell>
                    <TableCell className="font-mono">
                      {command.method} /{command.path}
                    </TableCell>
                    <TableCell className="whitespace-normal">{command.description}</TableCell>
                    <TableCell>{yesNo(command.relay_allowed)}</TableCell>
                  </TableRow>
                ))}
            </TableBody>
          </Table>
        )}
      </details>
    </div>
  );
}
