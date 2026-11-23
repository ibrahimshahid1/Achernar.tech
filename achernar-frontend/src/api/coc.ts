import { achernarApi } from "./achernar";

export interface CocContext {
    generation: number;
    connection_id: string;
    width: number;
    height: number;
}
export interface CocRoi { left: number; top: number; right: number; bottom: number }
export interface CocCaptureContext {
    camera_body: string | null;
    view: "wide_field" | "all_sky" | "telescope" | "unknown";
    optics: {
        kind: "lens" | "telescope" | "unknown";
        lens_model: string | null;
        focal_length_mm: number | null;
        telescope: string | null;
        barlow: number | null;
    };
}
export const emptyCaptureContext = (): CocCaptureContext => ({ camera_body: null, view: "unknown",
    optics: { kind: "unknown", lens_model: null, focal_length_mm: null, telescope: null, barlow: null } });
const captureContextDeclared = (capture: CocCaptureContext) => capture.view !== "unknown" || capture.camera_body !== null
    || capture.optics.kind !== "unknown" || capture.optics.lens_model !== null || capture.optics.focal_length_mm !== null
    || capture.optics.telescope !== null || capture.optics.barlow !== null;

export function validCaptureContext(value: CocCaptureContext | undefined): boolean {
    if (!value || !value.optics) return false;
    const { optics } = value;
    if (![value.camera_body, optics.lens_model, optics.telescope].every((name) => name === null
        || typeof name === "string" && name.trim().length > 0 && new TextEncoder().encode(name).length <= 200)) return false;
    if (![optics.focal_length_mm, optics.barlow].every((number) => number === null
        || typeof number === "number" && Number.isFinite(number) && number > 0)) return false;
    if (optics.kind === "lens" && (optics.telescope !== null || optics.barlow !== null)
        || optics.kind === "telescope" && optics.lens_model !== null
        || optics.kind === "unknown" && (optics.lens_model !== null || optics.telescope !== null || optics.barlow !== null)
        || !["lens", "telescope", "unknown"].includes(optics.kind)) return false;
    return (value.view === "wide_field" || value.view === "all_sky") && optics.kind === "lens"
        || value.view === "telescope" && optics.kind === "telescope" || value.view === "unknown";
}

export interface CocSample {
    sample_id: string;
    context: CocContext;
    source_timestamp: number;
    received_at: string;
    source_format: string;
    frame_counter: number;
    inference_ms: number;
    model: string;
    model_sha256: string;
    image_size: number;
    input_png_base64: string;
    overlay_png_base64: string;
    roi: CocRoi | null;
    capture_context: CocCaptureContext;
    local_camera_qualified: false;
    model_training_domain: string;
    summary: {
        status: string; reason: string | null;
        cloud_area_fraction_of_roi: number | null;
        contamination_area_fraction_of_roi: number | null;
        cloud_fraction_of_classified_sky: number | null;
        probability_calibrated: false;
        runtime_eligible: false;
    };
}
export interface CocStatus {
    contract_version: "coc-segmentation-v1";
    shadow_only: true;
    runtime_eligible: false;
    enabled: boolean;
    model: string;
    status: string;
    reason: string | null;
    models: { id: string; loaded: boolean; model_sha256: string | null; error: string | null }[];
    latest: CocSample | null;
    roi: CocRoi | null;
    roi_valid_for_current_camera: boolean;
    capture_context: CocCaptureContext;
    capture_context_valid_for_current_camera: boolean;
    capture_frame_context: CocContext | null;
    local_camera_qualified: false;
    model_training_domain: string;
}

/** A cached status response must never redeclare old optics on a new stream. */
export function captureContextForFrame(status: CocStatus | undefined, frame: CocContext | null): CocCaptureContext {
    const bound = status?.capture_frame_context;
    return status?.capture_context_valid_for_current_camera && bound && frame
        && bound.connection_id === frame.connection_id && bound.generation === frame.generation
        && bound.width === frame.width && bound.height === frame.height ? status.capture_context : emptyCaptureContext();
}

export function validRoi(roi: CocRoi): boolean {
    return Object.values(roi).every(Number.isFinite) && roi.left >= 0 && roi.top >= 0
        && roi.right <= 1 && roi.bottom <= 1 && roi.right > roi.left && roi.bottom > roi.top;
}

export function freshCocSample(status: CocStatus | undefined, failed: boolean, updatedAt: number,
    now: number, cameraId: string | null, streaming: boolean, frame?: {stream_generation?: number; width?: number; height?: number} | null): CocSample | null {
    const sample = status?.latest;
    if (!status?.enabled || status.status !== "ready" || failed || !updatedAt || now - updatedAt > 4000
        || !streaming || !cameraId || sample?.context.connection_id !== cameraId
        || !frame || sample.context.generation !== frame.stream_generation || sample.context.width !== frame.width || sample.context.height !== frame.height
        || !Number.isFinite(sample.source_timestamp) || now / 1000 - sample.source_timestamp > 5
        || now / 1000 - sample.source_timestamp < -1) return null;
    return sample;
}

async function request<T>(action: string, payload: Record<string, unknown> = {}): Promise<T> {
    const response = await achernarApi.command(action, payload);
    if (response.pending) throw new Error("COC request is still pending; refresh status before retrying.");
    if (response.ok === false) throw new Error(response.error ?? "COC request failed.");
    return response.payload as T;
}

export const cocApi = {
    async status(): Promise<CocStatus> {
        const value = await request<CocStatus>("coc.status");
        if (value?.contract_version !== "coc-segmentation-v1" || value.shadow_only !== true
            || value.runtime_eligible !== false || !Array.isArray(value.models)
            || !validCaptureContext(value.capture_context) || value.local_camera_qualified !== false) {
            throw new Error("The daemon does not expose the expected COC shadow contract.");
        }
        return value;
    },
    configure(enabled: boolean, model: string, roi: CocRoi | null, context: CocContext | null,
        captureContext: CocCaptureContext = emptyCaptureContext()): Promise<CocStatus> {
        if (roi && (!validRoi(roi) || !context)) return Promise.reject(new Error("Select a valid sky region on a current frame."));
        if (!validCaptureContext(captureContext)) return Promise.reject(new Error("Camera view and optics must agree; use positive measurements or leave unknown values blank."));
        if (captureContextDeclared(captureContext) && !context)
            return Promise.reject(new Error("Apply camera view details to a current frame."));
        return request("coc.configure", { enabled, model, roi, context, capture_context: captureContext });
    },
    freeze(sampleId: string): Promise<CocSample> {
        return request("coc.freeze_sample", { sample_id: sampleId });
    },
    save(sampleId: string, notes: string): Promise<{ status: string; sample_id: string; path: string; training_approved: false }> {
        return request("coc.save_sample", { sample_id: sampleId, notes });
    },
};
