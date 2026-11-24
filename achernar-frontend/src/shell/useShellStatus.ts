/*
 * Hooks over the status store for the shell's chips. Each selects only what
 * it shows, so a 1 Hz tick re-renders only the chips whose words change.
 */

import { useEffect, useRef } from "react";
import { useShallow } from "zustand/react/shallow";
import { currentCommandTransport } from "@/lib/capabilities";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { StatusView } from "@/lib/status/statusView";
import { useSessionFacts } from "./alertFeed";
import { announce } from "./shellUi";
import { linkView, rigTransport } from "./statusViews";
import { measurementsSocketUrl } from "./useAlertFeed";

export function useLinkView(): StatusView {
  const input = useStatusStore(useShallow((s) => ({ now: s.now, data: s.data, fetchedAt: s.fetchedAt, failed: s.failed, lastGood: s.lastGood })));
  const facts = useSessionFacts((s) => s.facts);
  return linkView(input, facts);
}

/** "Direct", "Via relay", "Commands via relay · measurements direct". */
export function useRigTransport(): string {
  return rigTransport(currentCommandTransport(), measurementsSocketUrl());
}

/** Announces link changes politely ("Link live", "Link lost"), not every age tick (plan 4.7). */
export function useLinkAnnouncements(): void {
  const view = useLinkView();
  const previous = useRef<string | null>(null);
  const words = view.label;
  useEffect(() => {
    const before = previous.current;
    previous.current = words;
    // The first words of a page ("Connecting…") are not a change.
    if (before === null || before === words) return;
    announce(words);
  }, [words]);
}
