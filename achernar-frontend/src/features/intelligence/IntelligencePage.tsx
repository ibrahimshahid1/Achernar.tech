import { lazy, Suspense } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation } from "react-router-dom";
import type { FocusDriftResponse } from "@/api/achernar";
import { cocApi } from "@/api/coc";
import { Pane } from "@/components/instrument/Pane";
import { PlannedNotice } from "@/components/instrument/PlannedNotice";
import { Button } from "@/components/ui/button";
import { env } from "@/env";
import { useFocusRunStatus } from "@/features/observe/focus/useFocusRunStatus";
import { qualityState } from "@/features/observe/inspector/qualityModel";
import { cameraIsStreaming } from "@/features/overview/overviewCamera";
import { getHardwareTransport } from "@/lib/runtime";
import { defaultTelemetrySocketUrl } from "@/lib/telemetry/daemonSocket";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { useVisionFeed } from "@/lib/telemetry/visionObservation";
import { Annunciator } from "./Annunciator";
import { engagedModes, focusAdvisory, shadowModels } from "./automationModel";
import { ModelStates } from "./ModelStates";

const DriftHistory = lazy(() => import("./DriftHistory"));
const CloudValidationPanel = lazy(() => import("./cloud/CloudValidationPanel"));

function CloudValidation() {
  const data = useStatusStore((s) => s.data);
  const camera = data?.camera;
  return (
    <Suspense fallback={<p className="p-3">Loading cloud validation…</p>}>
      <CloudValidationPanel
        key={data?.daemon_id ?? data?.hardware_id}
        cameraConnectionId={camera?.connection_id ?? null}
        streaming={camera?.streaming === true}
        currentFrame={camera?.latest_frame}
      />
    </Suspense>
  );
}

const LADDER = [
  { level: "L0", name: "Classical", meaning: "Classical measurement and operator-commanded control." },
  { level: "L1", name: "Advisory", meaning: "The system offers advice for an operator to act on." },
  { level: "L2", name: "Proposal", meaning: "The proposed action is logged beside what happened.", planned: true },
  { level: "L3", name: "Supervised", meaning: "Bounded autonomous actions under supervision.", planned: true },
  {
    level: "L4–L5",
    name: "Advanced",
    meaning: "Validated per-rig adaptation and coordinated operation.",
    planned: true,
  },
] as const;

function AutonomyLadder({ advisory }: { advisory: boolean }) {
  return (
    <Pane title="Autonomy ladder" id="autonomy" bodyClassName="p-2">
      <dl className="grid gap-1">
        {LADDER.map((rung) => (
          <div className="border-b border-border-subtle px-2 py-1.5 last:border-b-0" key={rung.level}>
            <dt className="flex flex-wrap items-baseline gap-2 font-medium">
              <span className="font-mono text-xs text-fg-secondary">{rung.level}</span>
              {rung.name}
              {"planned" in rung && <span className="text-xs text-fg-secondary">Planned</span>}
              {rung.level === "L1" && advisory && <span className="text-xs text-fg-secondary">Focus drift</span>}
            </dt>
            <dd className="text-sm text-fg-secondary">{rung.meaning}</dd>
          </div>
        ))}
      </dl>
    </Pane>
  );
}

function IntelligenceSummary() {
  const data = useStatusStore((s) => s.data);
  const rig = useStatusStore((s) => s.lastGood?.daemon_id ?? s.lastGood?.hardware_id ?? "");
  const now = useStatusStore((s) => s.now);
  const focus = useFocusRunStatus();
  const vision = useVisionFeed();
  const coc = useQuery({
    queryKey: ["intelligence", "coc", getHardwareTransport(), rig],
    enabled: !!data,
    queryFn: cocApi.status,
    refetchInterval: 10_000,
    staleTime: 10_000,
    retry: false,
  });
  const drift = useQuery<FocusDriftResponse>({
    queryKey: ["focus-drift", env.daemonApiBase, data?.daemon_id],
    enabled: false,
  });
  const currentCoc = data && !coc.isError && now - coc.dataUpdatedAt < 15_000 ? coc.data : undefined;
  const currentDrift = data && !drift.isError && now - drift.dataUpdatedAt <= 60_000 ? drift.data : undefined;
  const camera = data?.camera;
  const visionAvailable = defaultTelemetrySocketUrl() !== null;
  const { obs } = qualityState(vision, visionAvailable, cameraIsStreaming(camera), camera?.latest_frame?.format);
  const advice = data ? focusAdvisory(currentDrift) : { label: "Unknown" };
  const shadow = shadowModels(currentCoc, obs);
  return (
    <div className="mx-auto grid w-full max-w-440 gap-px bg-border">
      <Annunciator
        now={now}
        rig={rig}
        engaged={engagedModes(data, focus)}
        advisory={advice}
        fqe={shadow.focus}
        coc={shadow.cloud}
      />
      <div className="grid items-start gap-px bg-border lg:grid-cols-2">
        <AutonomyLadder advisory={currentDrift?.status === "ok" && currentDrift.refocus_recommended != null} />
        <Pane title="Compute profile" id="compute" bodyClassName="p-2">
          <PlannedNotice
            feature="Compute profile selection (Efficient · Balanced · Quality)"
            requires="validated model variants in the daemon"
          />
          <p className="mt-1 text-sm text-fg-secondary">
            Selects the model variant independently of the autonomy level.
          </p>
        </Pane>
      </div>
      <ModelStates coc={currentCoc} observation={obs} error={coc.error?.message} />
      <Suspense fallback={<p className="bg-surface-1 p-2">Loading focus drift…</p>}>
        <DriftHistory />
      </Suspense>
    </div>
  );
}

export function IntelligencePage() {
  const cloud = useLocation().pathname.replace(/\/+$/, "") === "/intelligence/cloud";
  return (
    <div className="h-full min-w-0 overflow-y-auto bg-surface-1" data-slot="intelligence">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 border-b border-border px-3 py-2">
        <h1 className="text-base font-semibold">Intelligence</h1>
        <nav aria-label="Intelligence views" className="flex flex-wrap gap-1">
          <Button asChild variant={cloud ? "ghost" : "outline"} size="sm">
            <Link to="/intelligence" aria-current={!cloud ? "page" : undefined}>
              Automation &amp; models
            </Link>
          </Button>
          <Button asChild variant={cloud ? "outline" : "ghost"} size="sm">
            <Link to="/intelligence/cloud" aria-current={cloud ? "page" : undefined}>
              Cloud validation
            </Link>
          </Button>
        </nav>
      </div>
      {cloud ? <CloudValidation /> : <IntelligenceSummary />}
    </div>
  );
}
