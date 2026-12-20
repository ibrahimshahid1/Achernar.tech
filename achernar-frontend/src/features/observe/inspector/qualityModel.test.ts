import { expect, it } from "vitest";
import { mapSharedObservation } from "@/lib/telemetry/visionObservation";
import { daemonObservation, withPlaceholderZeros } from "@/lib/telemetry/visionObservation.fixtures";
import { qualityState, spread } from "./qualityModel";

it("treats log sigma as a multiplicative spread", () => {
  expect(spread(2, Math.log(2))).toBe("1.00–4.00 px");
  expect(spread(2, 0)).toBe("2.00–2.00 px");
  expect(spread(null, 0)).toBe("—");
  expect(spread(1, -1)).toBe("—");
});
it("rejects relay-only, disconnected, stale and preview measurements", () => {
  const observation = mapSharedObservation(daemonObservation("Valid"));
  const feed = { observation, last: observation, ageMs: 500 };
  expect(qualityState(feed, false, true).chip.level).toBe("unsupported");
  expect(qualityState(feed, true, false).obs).toBeNull();
  expect(qualityState({ ...feed, observation: null }, true, true).chip.level).toBe("stale");
  for (const format of ["Mjpeg", "RGB24", "YUV422"]) expect(qualityState(feed, true, true, format).obs).toBeNull();
  expect(qualityState(feed, true, true, "Mono16").obs?.hfrPx).toBe(2.1);
});
it("S5 · only a measured frame can yield a zero background or star count", () => {
  for (const status of ["EmptyFrame", "AnalysisUnavailable"] as const) {
    const observation = mapSharedObservation(withPlaceholderZeros(daemonObservation(status)));
    const { obs } = qualityState({ observation, last: observation, ageMs: 0 }, true, true, "Mono16");
    expect(obs).toMatchObject({
      starCount: null,
      starRejections: null,
      backgroundAdu: null,
      saturationFraction: null,
      cloudProbability: null,
    });
  }
});
