import { describe, expect, it } from "vitest";
import { mapDaemonLink, transportLabel, type DaemonLinkInput, type LinkTransport } from "./mapLink";
import { chip } from "./testing";

const NOW = 1_800_000_000_000;

describe("daemon link (plan 4.3, TopNav row)", () => {
  it.each<[string, DaemonLinkInput, string, string]>([
    ["connecting: first request in flight", { now: NOW, lastFreshAt: null, fresh: false, failed: false }, "active", "Connecting…"],
    ["live", { now: NOW, lastFreshAt: NOW - 400, fresh: true, failed: false }, "normal", "Live · 0.4 s"],
    ["stale: slow responses (S6)", { now: NOW, lastFreshAt: NOW - 6_000, fresh: false, failed: false }, "caution", "Stale · 6 s"],
    ["not connected: never reached this page session (S2)", { now: NOW, lastFreshAt: null, fresh: false, failed: true }, "off", "Not connected"],
    ["link lost: reached, then lost (S2)", { now: NOW, lastFreshAt: NOW - 42_000, fresh: false, failed: true }, "serious", "Link lost · 00:42"],
    [
      "link lost, clock from lostAt",
      { now: NOW, lastFreshAt: NOW - 90_000, lostAt: NOW - 42_000, fresh: false, failed: true },
      "serious",
      "Link lost · 00:42",
    ],
    [
      "critical: lost during an exposure",
      { now: NOW, lastFreshAt: NOW - 5_000, fresh: false, failed: true, activeAtLoss: "exposure" },
      "critical",
      "Link lost during exposure · 00:05",
    ],
    [
      "critical: lost during motion",
      { now: NOW, lastFreshAt: NOW - 5_000, fresh: false, failed: true, activeAtLoss: "motion" },
      "critical",
      "Link lost during motion · 00:05",
    ],
    [
      "stale is not critical even when something was active",
      { now: NOW, lastFreshAt: NOW - 6_000, fresh: false, failed: false, activeAtLoss: "exposure" },
      "caution",
      "Stale · 6 s",
    ],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapDaemonLink(input))).toEqual([level, text]);
  });
});

describe("transport label (plan 4.3, transport row; 4.6)", () => {
  it.each<[LinkTransport, LinkTransport | null | undefined, string]>([
    ["direct", undefined, "Direct"],
    ["relay", undefined, "Via relay"],
    ["relay", "relay", "Via relay"],
    ["direct", null, "Direct"],
    ["relay", "direct", "Commands via relay · measurements direct"],
  ])("commands %s, measurements %s", (commands, measurements, text) => {
    expect(transportLabel(commands, measurements)).toBe(text);
  });
});
