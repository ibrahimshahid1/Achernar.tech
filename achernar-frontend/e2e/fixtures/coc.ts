import type { CocCaptureContext, CocSample, CocStatus } from "../../src/api/coc";
import { r50Scenario } from "./scenarios";

const SAMPLE_PNG =
  "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGNwaDgDRAwQCgApLgYxDiXJ8AAAAABJRU5ErkJggg==";

export function cocFixture(focuser = false) {
  const scenario = r50Scenario({ focuser });
  if (scenario.status === "fail") throw Error("expected the R50 fixture");
  const camera = scenario.status.camera as {
    connection_id: string;
    latest_frame: { stream_generation: number; width: number; height: number; format: string };
  };
  const { stream_generation: generation, width, height } = camera.latest_frame;
  const context = { connection_id: camera.connection_id, generation, width, height };
  const capture: CocCaptureContext = {
    camera_body: null,
    view: "unknown",
    optics: { kind: "unknown", lens_model: null, focal_length_mm: null, telescope: null, barlow: null },
  };
  const sample: CocSample = {
    sample_id: "review-frame",
    context,
    source_timestamp: Date.now() / 1000,
    received_at: new Date().toISOString(),
    source_format: "Mjpeg",
    frame_counter: 3,
    inference_ms: 2.5,
    model: "teacher",
    model_sha256: "b".repeat(64),
    image_size: 2,
    input_png_base64: SAMPLE_PNG,
    overlay_png_base64: SAMPLE_PNG,
    roi: null,
    capture_context: capture,
    local_camera_qualified: false,
    model_training_domain: "all-sky",
    summary: {
      status: "unavailable",
      reason: "capture_domain_required",
      cloud_area_fraction_of_roi: null,
      contamination_area_fraction_of_roi: null,
      cloud_fraction_of_classified_sky: null,
      probability_calibrated: false,
      runtime_eligible: false,
    },
  };
  const status: CocStatus = {
    contract_version: "coc-segmentation-v1",
    shadow_only: true,
    runtime_eligible: false,
    enabled: true,
    model: "teacher",
    status: "ready",
    reason: null,
    models: [
      { id: "teacher", loaded: true, model_sha256: sample.model_sha256, error: null },
      { id: "human", loaded: false, model_sha256: null, error: "Missing bundle" },
    ],
    latest: sample,
    roi: null,
    roi_valid_for_current_camera: false,
    capture_context: capture,
    capture_context_valid_for_current_camera: false,
    capture_frame_context: null,
    local_camera_qualified: false,
    model_training_domain: "all-sky",
  };
  scenario.derived.push("COC ready shadow fixture, bound to the recorded R50 connection and frame generation");
  scenario.replies["coc.status"] = { status: 200, body: status };
  scenario.replies["coc.configure"] = { status: 200, body: status };
  scenario.replies["coc.freeze_sample"] = { status: 200, body: sample };
  scenario.replies["coc.save_sample"] = {
    status: 200,
    body: { status: "saved", sample_id: sample.sample_id, path: "/reviews/review-frame", training_approved: false },
  };
  scenario.replies["GET focus/drift"] = { status: 200, body: { status: "uninitialized" } };
  scenario.replies["GET focus/drift/history"] = { status: 200, body: { events: [] } };
  return { scenario, sample, status, camera };
}
