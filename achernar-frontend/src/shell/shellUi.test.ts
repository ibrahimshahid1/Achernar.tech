import { afterEach, describe, expect, it } from "vitest";
import { usePrefs } from "@/lib/theme/prefs";
import { NIGHT_LEAVE_HINT, nightPress, pressNight, resetNightPressForTests, useAnnouncer, useNotices } from "./shellUi";

afterEach(() => {
  resetNightPressForTests();
  usePrefs.setState({ theme: "graphite", dayTheme: "graphite", nightLevel: 0.4 });
  useNotices.setState({ notice: null });
});

describe("nightPress (plan 3.4, 5.7)", () => {
  it("enters Night outside it and opens a 3 s window", () => {
    expect(nightPress(false, 0, 1000)).toEqual({ outcome: "entered", armedUntil: 4000 });
  });
  it("leaves on a second press within 3 s", () => {
    expect(nightPress(true, 4000, 3999)).toEqual({ outcome: "left", armedUntil: 0 });
    expect(nightPress(true, 4000, 4000)).toEqual({ outcome: "left", armedUntil: 0 });
  });
  it("a first press later in Night only arms", () => {
    expect(nightPress(true, 4000, 9000)).toEqual({ outcome: "armed", armedUntil: 12000 });
  });
});

describe("pressNight", () => {
  it("enters, leaves within 3 s, and asks again after it", () => {
    expect(pressNight(1000)).toBe("entered");
    expect(usePrefs.getState().theme).toBe("night");
    expect(pressNight(2000)).toBe("left");
    expect(usePrefs.getState().theme).toBe("graphite");

    pressNight(10_000);
    expect(pressNight(20_000)).toBe("armed");
    expect(usePrefs.getState().theme).toBe("night");
    expect(useNotices.getState().notice?.text).toBe(NIGHT_LEAVE_HINT);
    expect(useAnnouncer.getState().polite?.text).toBe(NIGHT_LEAVE_HINT);
    expect(pressNight(22_000)).toBe("left");
    expect(usePrefs.getState().theme).toBe("graphite");
    expect(useNotices.getState().notice).toBeNull();
  });

  it("returns to the day theme Night was entered from", () => {
    usePrefs.setState({ theme: "daylight", dayTheme: "daylight" });
    pressNight(1000);
    pressNight(1500);
    expect(usePrefs.getState().theme).toBe("daylight");
  });
});
