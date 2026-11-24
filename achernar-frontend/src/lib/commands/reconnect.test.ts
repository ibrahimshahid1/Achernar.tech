import { describe, expect, it } from "vitest";
import { activeReconnectRejection } from "./reconnect";

describe("activeReconnectRejection", () => {
  const rejection = { connectionId: "c1", at: 1, message: "reconnect" };

  it("holds until a new connection id appears", () => {
    expect(activeReconnectRejection(rejection, "c1")).toBe(rejection);
    expect(activeReconnectRejection(rejection, "c2")).toBeNull();
    expect(activeReconnectRejection(rejection, null)).toBeNull();
  });

  it("holds while the connection is unknown (stale status)", () => {
    expect(activeReconnectRejection(rejection, undefined)).toBe(rejection);
  });

  it("does not apply when the refused connection was unknown", () => {
    expect(activeReconnectRejection({ ...rejection, connectionId: null }, "c1")).toBeNull();
  });
});
