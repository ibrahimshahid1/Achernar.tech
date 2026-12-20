import { expect, it } from "vitest";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import { forgetConnection, reconnectPayload, rememberConnection } from "./connections";

it("only reuses a known address for the same rig and connection, including after a link loss", () => {
  const payload = { driver: "alpaca", option: "http://127.0.0.1:32323#device=0" };
  const lost = { connected: false, daemon_id: "daemon", hardware_id: "rig" };
  const connected = {
    ...lost,
    connected: true,
    mount: { connected: true, connection_id: "a", ra: 1, dec: 2, tracking: false },
  };
  const previous = useStatusStore.getState().data;
  try {
    rememberConnection("mount", payload, lost);
    expect(reconnectPayload("mount", lost)).toBeUndefined();
    rememberConnection("mount", payload, connected);
    useStatusStore.setState({ data: lost });
    expect(reconnectPayload("mount", lost)).toEqual(payload);
    expect(reconnectPayload("mount", { ...lost, hardware_id: "other" })).toBeUndefined();
    useStatusStore.setState({ data: { ...connected, mount: { ...connected.mount, connection_id: "b" } } });
    useStatusStore.setState({ data: lost });
    expect(reconnectPayload("mount", lost)).toBeUndefined();
    rememberConnection("mount", payload, connected);
    useStatusStore.setState({ data: { ...lost, daemon_id: "replacement" } });
    expect(reconnectPayload("mount", lost)).toBeUndefined();
  } finally {
    forgetConnection("mount");
    useStatusStore.setState({ data: previous });
  }
});
