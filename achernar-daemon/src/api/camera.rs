use axum::{extract::Query, extract::State, http::StatusCode, Json};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::api::api_error::ApiError;
use crate::equipment::types::{DeviceError, ErrorClass, OpOutcome};
use crate::hardware::camera::{CamParam, FrameData, OlsCamera, StreamFormat};
use crate::hardware::ols_ffi::{OlsCamOptionId, OlsCamOptionType, OlsStreamType};
use crate::state::{AppState, CameraActivity};
use crate::storage::capture_archive::ArchiveReservation;
use crate::storage::capture_retention::{
    validate_retention_policy, RetentionAcknowledgement, RetentionDecision, RetentionPolicy,
};

/// Capture integration with the equipment layer (H1, H16, H17, H22, D7).
pub(crate) mod equipment;
pub(crate) mod recovery;

use equipment::{AcquisitionPath, CaptureEquipment, ExposureInterval};

#[derive(Debug, Clone, Deserialize)]
pub struct CaptureParams {
    pub client_request_id: Option<String>,
    pub exposure: f64,
    pub gain: Option<u32>,
    pub offset: Option<u32>,
    pub binning: Option<u32>,
    pub filter: Option<String>,
    pub temperature: Option<f64>,
    /// Session this exposure belongs to. Captures grouped by session are what
    /// make leakage-safe train/test splits possible later.
    #[serde(default)]
    pub session_id: Option<String>,
    /// light | dark | flat | bias | focus | preview | verification
    #[serde(default)]
    pub capture_type: Option<String>,
    /// Camera originals are retained by default. Destructive policies remain
    /// unavailable until archive persistence/recovery qualification (A12).
    #[serde(default)]
    pub retention_policy: RetentionPolicy,
    #[serde(default)]
    pub retention_acknowledgement: Option<RetentionAcknowledgement>,
    /// Who asked for the capture (H22): the operator by default. A
    /// sequencer, trigger or policy names itself
    /// (`{"kind": "trigger", "rule": "..."}`) so that an active resume block
    /// refuses it with HTTP 423.
    #[serde(default)]
    pub source: equipment::CaptureSource,
}

/// One artifact of a committed capture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapturedAssetInfo {
    /// native_raw | camera_jpeg | sensor_fits | analysis_luma | thumbnail
    pub role: String,
    pub media_type: String,
    /// Relative to the capture root, so the archive can be relocated.
    pub relative_path: String,
    pub byte_length: i64,
    pub sha256: String,
}

/// Result of a capture.
///
/// Reports the whole bundle rather than one ambiguous `path`: a mirrorless
/// body set to RAW+JPEG produces two native files plus a derived FITS, and
/// collapsing that to a single path throws away everything a consumer needs to
/// find the canonical bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageData {
    pub client_request_id: Option<String>,
    /// Identifies the capture attempt, allocated before the camera is
    /// commanded so a failure is still traceable.
    pub capture_id: String,
    /// The `frames` row. Every asset below belongs to it.
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub status: String,
    pub width: u32,
    pub height: u32,
    /// Directory holding the bundle, relative to the capture root.
    pub relative_dir: String,
    pub assets: Vec<CapturedAssetInfo>,
    /// Deprecated: relative path of the canonical asset.
    ///
    /// Kept so existing clients that read a single `path` keep working while
    /// they migrate to `assets`. It cannot express a RAW+JPEG capture, which is
    /// the whole reason `assets` exists — new code should not use it.
    pub path: Option<String>,
    pub retention: RetentionDecision,
    pub metadata: ImageMetadata,
    /// What the equipment layer recorded for this frame: the filter and
    /// whether a wheel verified it, the focuser position, the window's clock
    /// quality and finalisation, and the FITS keywords written. The full
    /// record is the frame's `acquisition_json.equipment` and its
    /// `exposure_device_windows` row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub equipment: Option<serde_json::Value>,
}

/// Canonical asset for the legacy `path` field: the native RAW if there is
/// one, else the first asset recorded.
fn legacy_path(assets: &[CapturedAssetInfo]) -> Option<String> {
    assets
        .iter()
        .find(|a| a.role == "native_raw")
        .or_else(|| assets.first())
        .map(|a| a.relative_path.clone())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageMetadata {
    #[serde(default)]
    pub aborted: bool,
    /// Exposure the hardware actually delivered, in seconds, read back from
    /// the camera. On a DSLR this is the shutter-ladder step that was selected,
    /// which is not necessarily what was requested.
    pub exposure: f64,
    /// Exposure that was asked for, kept so the two can be compared.
    pub requested_exposure: f64,
    /// Signed difference between request and delivery, in stops.
    pub exposure_error_stops: f64,
    pub gain: u32,
    /// ISO speed, for bodies whose gain control is an ISO enumeration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iso: Option<f64>,
    /// The camera's own shutter label ("1/125", "30"), when it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shutter: Option<String>,
    pub temperature: Option<f64>,
    /// Whether `temperature` was measured, estimated, or absent.
    pub temperature_state: String,
    /// Start of exposure, from the driver's own clock reading taken
    /// immediately before the trigger — this is the FITS `DATE-OBS`, not a
    /// timestamp generated after the download finished.
    pub timestamp: String,
    pub completed_at: String,
    /// Non-fatal problems the operator should see.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Outcome of pushing one requested setting onto the camera.
struct Applied {
    /// The physical value the hardware ended up at.
    value: f64,
    /// The camera's own label for it, when the control is an enumeration.
    label: Option<String>,
}

/// Requires two completed frame counters after a settings write. The first
/// post-write callback may belong to an exposure that was already in flight.
/// This small pure gate keeps that provenance rule testable without hardware.
#[derive(Debug)]
struct FreshFrameGate {
    baseline: Option<i32>,
    first_seen_without_baseline: Option<i32>,
}

impl FreshFrameGate {
    fn new(baseline: Option<i32>) -> Self {
        Self {
            baseline,
            first_seen_without_baseline: None,
        }
    }

    fn accepts(&mut self, counter: i32) -> bool {
        match self.baseline {
            Some(baseline) => i64::from(counter) - i64::from(baseline) >= 2,
            None => match self.first_seen_without_baseline {
                Some(first) => i64::from(counter) - i64::from(first) >= 1,
                None => {
                    self.first_seen_without_baseline = Some(counter);
                    false
                }
            },
        }
    }
}

/// When each stream frame arrived, by the host clock: the accepted frame's
/// arrival, and the stream's frame period once two consecutive counters
/// were seen. Together they bound a stream exposure's window, because OLS
/// stamps a stream frame on delivery (`FrameData::unix_timestamp`, the
/// `host_arrival` clock), not at exposure start. The daemon's poll time
/// stands in only for a frame without a usable stamp.
#[derive(Debug, Default)]
struct FrameArrivals {
    /// The last counter seen, its arrival, and whether that is OLS's stamp.
    last: Option<(i32, f64, bool)>,
    interval_s: Option<f64>,
}

impl FrameArrivals {
    /// Note `counter`, stamped `stamp` by OLS and polled at `polled_at`;
    /// returns its arrival: the stamp, or the first poll that saw it when
    /// the stamp is not a usable time.
    fn observe(&mut self, counter: i32, stamp: f64, polled_at: f64) -> f64 {
        match self.last {
            Some((seen, at, _)) if seen == counter => at,
            previous => {
                let stamped = stamp.is_finite() && stamp > 0.0;
                let at = if stamped { stamp } else { polled_at };
                // A period only from two arrivals on the same clock basis.
                if let Some((seen, before, before_stamped)) = previous {
                    if i64::from(counter) - i64::from(seen) == 1
                        && before_stamped == stamped
                        && at > before
                    {
                        self.interval_s = Some(at - before);
                    }
                }
                self.last = Some((counter, at, stamped));
                at
            }
        }
    }

    fn interval_s(&self) -> Option<f64> {
        self.interval_s
    }
}

#[derive(Debug, Deserialize)]
pub struct StreamStartQuery {
    /// Optional index into GET /camera/formats (selects resolution / binning).
    pub format_index: Option<usize>,
}

fn select_format(
    formats: &[StreamFormat],
    requested: Option<usize>,
) -> Result<(usize, StreamFormat), ApiError> {
    if formats.is_empty() {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "camera_has_no_formats",
            "The connected camera reports no acquisition formats",
        ));
    }
    // UVC descriptor order is device-defined.  In particular, inexpensive
    // cameras often advertise YUY2 before MJPEG; YUY2 is useful to the vision
    // loop but the browser preview encoder cannot display it yet.  An omitted
    // index means "give me a usable preview", while an explicit index remains
    // exact and is never silently substituted.
    let index = requested.unwrap_or_else(|| {
        formats
            .iter()
            .position(|format| format.format == OlsStreamType::Mjpeg)
            .or_else(|| {
                formats
                    .iter()
                    .position(|format| stream_type_previewable(format.format))
            })
            .unwrap_or(0)
    });
    let format = formats.get(index).copied().ok_or_else(|| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_camera_format",
            format!(
                "Format index {index} is invalid; the camera reports {} format(s)",
                formats.len()
            ),
        )
    })?;
    Ok((index, format))
}

/// Shared implementation used by direct HTTP, the Django relay and autofocus.
/// All camera commands pass through the same acquisition gate so behavior
/// cannot diverge between transports.
pub(crate) async fn start_stream_control(
    state: &AppState,
    format_index: Option<usize>,
) -> Result<serde_json::Value, ApiError> {
    let _acquisition = state.acquisition.lock().await;

    let runtime = state.camera_runtime.read().unwrap().clone();
    if runtime.connection_id.is_some() && runtime.activity == CameraActivity::Error {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "camera_reconnect_required",
            runtime.last_error.unwrap_or_else(|| {
                "Camera state is uncertain; disconnect and reconnect before streaming".to_string()
            }),
        ));
    }

    if *state.streaming.lock().unwrap() {
        let active = state.camera_runtime.read().unwrap().active_format_index;
        if format_index.is_none() || format_index == active {
            return Ok(serde_json::json!({
                "status": "streaming",
                "already_running": true,
                "format_index": active,
            }));
        }
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "camera_stream_already_running",
            "Stop the current stream before selecting another format",
        ));
    }

    let frame_store = state.latest_frame.clone();
    let (index, format, generation) = {
        let mut cam_lock = state.camera.lock().unwrap();
        let camera = cam_lock.as_mut().ok_or_else(ApiError::no_camera)?;
        let formats = camera
            .formats()
            .map_err(|e| ApiError::hardware(format!("Could not read camera formats: {e}")))?;
        let (index, format) = select_format(&formats, format_index)?;
        if camera.supports_still_capture() && !format.is_liveview() {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "still_stream_unarchived",
                "DSLR still streams cannot archive complete exposure bundles; use dedicated still capture (A02).",
            ));
        }

        // This is a new stream generation. Old preview/vision values must be
        // gone before a callback from the new device is allowed to arrive.
        state.clear_camera_observations();
        let generation = state.current_camera_generation();
        if let Err(error) = camera.start_stream(
            &format,
            frame_store,
            state.camera_config.saturation_adu,
            generation,
            state.camera_generation.clone(),
        ) {
            let message = format!(
                "Could not start camera stream: {error}. Disconnect and reconnect before retrying"
            );
            let mut runtime = state.camera_runtime.write().unwrap();
            runtime.activity = CameraActivity::Error;
            runtime.active_format_index = None;
            runtime.last_error = Some(message.clone());
            return Err(ApiError::hardware(message));
        }
        (index, format, generation)
    };

    *state.streaming.lock().unwrap() = true;
    let connection_id = {
        let mut runtime = state.camera_runtime.write().unwrap();
        runtime.activity = CameraActivity::Streaming;
        runtime.streaming = true;
        runtime.active_format_index = Some(index);
        runtime.operation_id = None;
        runtime.exposure_started_at = None;
        runtime.exposure_duration_s = None;
        runtime.last_error = None;
        runtime.connection_id.clone()
    };
    // A new stream generation: frame baselines from the old one are void (H2).
    equipment::emit_stream_restarted(&state.equipment, connection_id.as_deref(), generation);

    Ok(serde_json::json!({
        "status": "streaming",
        "already_running": false,
        "format_index": index,
        "format": format!("{:?}", format.format),
        "width": format.width,
        "height": format.height,
        "bin": format.bin,
        "roi_num": format.roi_num,
        "roi_den": format.roi_den,
        "mode": if format.is_liveview() { "liveview" } else { "still" },
    }))
}

/// Start the camera stream. Optionally pick a stream format / binning mode by
/// index (see GET /camera/formats); defaults to the first available format.
pub async fn start_stream(
    State(state): State<AppState>,
    Query(q): Query<StreamStartQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    start_stream_control(&state, q.format_index).await.map(Json)
}

/// Single-shot capture.
///
/// Takes one exposure through the driver's dedicated still path and commits it
/// to the canonical store. It does **not** read `state.latest_frame`.
///
/// That buffer is the preview bus: whatever frame most recently arrived from a
/// free-running stream. Sampling it for a science exposure meant the default
/// DSLR capture saved a low-resolution 8-bit live-view JPEG, stamped it with a
/// still-camera exposure, and produced no RAW at all — and even on a still
/// stream, a setting written mid-flight could land while an exposure was
/// already underway, so the frame returned carried the *previous* settings
/// under the new metadata. Neither is recoverable after the fact, because
/// nothing in the record says it happened.
pub async fn capture(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<ImageData>, ApiError> {
    perform_capture(state, recovery::parse_request(body)?)
        .await
        .map(Json)
}

/// Who a capture runs for, as the command gate sees it (H21).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CaptureOrigin {
    /// The gate's source: the operator on the direct API, the relay, or the
    /// automatic source the request names.
    pub source: crate::equipment::types::CommandSource,
    /// The compound operation this capture is one step of (a center loop's
    /// frame). Its permit already holds the camera domain, so the capture is
    /// authorised as a child step of it (O11 b) instead of claiming the
    /// camera again, which the gate would refuse with 409.
    pub parent: Option<crate::equipment::gate::StepOwner>,
}

impl CaptureOrigin {
    /// The direct API: the request's own source.
    pub fn direct(params: &CaptureParams) -> Self {
        Self {
            source: params.source.command_source_over(false),
            parent: None,
        }
    }

    /// The cloud relay: an operator request is audited as the relay; a
    /// trigger or policy keeps its own source.
    pub fn relay(params: &CaptureParams) -> Self {
        Self {
            source: params.source.command_source_over(true),
            parent: None,
        }
    }

    /// One step of `parent`, issued by `source` (the parent's own source).
    pub fn step_of(
        parent: crate::equipment::gate::StepOwner,
        source: crate::equipment::types::CommandSource,
    ) -> Self {
        Self {
            source,
            parent: Some(parent),
        }
    }
}

/// The capture implementation, shared by the HTTP handler above and the cloud
/// relay in `relay_commands.rs`.
///
/// One implementation on purpose. The relay used to carry its own copy, so
/// every fix had to be made twice and stayed correct only until someone forgot.
pub(crate) async fn perform_capture(
    state: AppState,
    params: CaptureParams,
) -> Result<ImageData, ApiError> {
    let origin = CaptureOrigin::direct(&params);
    perform_capture_as(state, params, origin).await
}

/// [`perform_capture`] for an explicit origin: the relay's source, or a step
/// of a compound operation that holds the camera (the center loop).
pub(crate) async fn perform_capture_as(
    state: AppState,
    params: CaptureParams,
    origin: CaptureOrigin,
) -> Result<ImageData, ApiError> {
    // Detach the hardware transaction from the HTTP request lifetime. If a
    // browser tab closes mid-exposure, Tokio keeps this task (and its ownership
    // gate) alive until the camera and local archive commit finish.
    let capture_id = uuid::Uuid::new_v4().to_string();
    if let Some(reply) = recovery::reserve(&state, &capture_id, &params).await? {
        return Ok(reply);
    }
    // The task that records completion must also outlive the caller.
    tokio::spawn(async move {
        let worker = tokio::spawn(perform_capture_owned(
            state.clone(),
            params,
            origin,
            capture_id.clone(),
        ));
        let result = worker.await.unwrap_or_else(|error| {
            let message = format!(
                "Capture task failed: {error}. Camera outcome is uncertain; \
                 reconnect or restart the daemon before another exposure"
            );
            tracing::error!("{message}");
            Err(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "capture_task_failed",
                message,
            ))
        });
        recovery::finish(&state, &capture_id, &result).await;
        result
    })
    .await
    .map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "capture_task_failed",
            e.to_string(),
        )
    })?
}

async fn perform_capture_owned(
    state: AppState,
    params: CaptureParams,
    origin: CaptureOrigin,
    capture_id: String,
) -> Result<ImageData, ApiError> {
    // Serialise everything that commands the camera. Held across the whole
    // exposure — which can be minutes — so a second request cannot change the
    // shutter out from under one already in flight.
    let _acquisition = state.acquisition.lock().await;
    // Declared after the acquisition guard so unwinding marks the outcome
    // uncertain before another waiting transaction can acquire the camera.
    let _panic_guard = CapturePanicGuard(&state.camera_runtime);

    let runtime = state.camera_runtime.read().unwrap().clone();
    if runtime.connection_id.is_some() && runtime.activity == CameraActivity::Error {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "camera_reconnect_required",
            runtime.last_error.unwrap_or_else(|| {
                "Camera state is uncertain; disconnect and reconnect before capturing".to_string()
            }),
        ));
    }

    let frame_id = uuid::Uuid::new_v4().to_string();
    let capture_type = params
        .capture_type
        .clone()
        .unwrap_or_else(|| "light".to_string());

    // Record the attempt before touching hardware, so a failure leaves a trace
    // instead of being indistinguishable from "nobody asked".
    let requested_json = serde_json::json!({
        "client_request_id": params.client_request_id,
        "exposure": params.exposure,
        "gain": params.gain,
        "offset": params.offset,
        "binning": params.binning,
        "filter": params.filter,
        "temperature": params.temperature,
        "capture_type": capture_type,
        "retention_policy": params.retention_policy,
        "retention_acknowledgement": params.retention_acknowledgement,
        "retention": RetentionDecision::for_request(params.retention_policy, true),
        "source": params.source,
        "command_source": origin.source.label(),
        "parent_command_id": origin.parent.as_ref().map(|parent| parent.command_id),
    });

    // The command gate (H21, H22): an automatic source is refused while a
    // resume block is active (423) or the safety state is not confirmed safe
    // (422). Decided before the camera is marked exposing; the refusal is
    // audited by the gate and recorded as a failed attempt here. A step of a
    // compound operation is a child of its permit (O11 b).
    let source = origin.source.clone();
    let authorization = match equipment::authorize_capture(
        &state.equipment,
        &source,
        origin.parent.as_ref(),
        &capture_type,
        serde_json::json!({"capture_id": capture_id, "request": requested_json}),
    ) {
        Ok(authorization) => authorization,
        Err(refusal) => {
            let error = ApiError::new(
                StatusCode::from_u16(refusal.http_status()).unwrap_or(StatusCode::CONFLICT),
                refusal.code(),
                format!("Capture refused: {refusal}"),
            );
            tracing::warn!("Capture {capture_id} refused by the command gate: {refusal}");
            if state
                .capture_store
                .begin_attempt(
                    state.local_store.pool(),
                    &capture_id,
                    params.session_id.as_deref(),
                    &state.rig_id,
                    &requested_json,
                )
                .await
                .is_ok()
            {
                state
                    .capture_store
                    .fail_attempt(state.local_store.pool(), &capture_id, &error.message)
                    .await;
            }
            return Err(error);
        }
    };

    let runtime_now = {
        let mut runtime = state.camera_runtime.write().unwrap();
        runtime.activity = CameraActivity::Exposing;
        runtime.bulb = Default::default();
        runtime.operation_id = Some(capture_id.clone());
        runtime.client_request_id = params.client_request_id.clone();
        runtime.exposure_started_at = Some(chrono::Utc::now());
        runtime.exposure_duration_s = Some(params.exposure);
        runtime.last_error = None;
        runtime.clone()
    };

    tracing::info!(
        "Capture {capture_id}: {}s, gain {:?}, type {capture_type}",
        params.exposure,
        params.gain
    );

    let mut link = CaptureLink {
        hooks: equipment::CaptureHooks::new(
            std::sync::Arc::clone(&state.equipment),
            &runtime_now,
            &capture_id,
            &frame_id,
        ),
        input: equipment::AssemblyInput {
            frame_id: frame_id.clone(),
            client_filter: params.filter.clone(),
            blocks_at_start: authorization.blocks.clone(),
            source: source.clone(),
            command_id: Some(authorization.command.command_id),
        },
        window_start: None,
    };

    if let Err(e) = state
        .capture_store
        .begin_attempt(
            state.local_store.pool(),
            &capture_id,
            params.session_id.as_deref(),
            &state.rig_id,
            &requested_json,
        )
        .await
    {
        tracing::error!("Could not record capture attempt: {e}");
        finish_capture_runtime(&state, Some(e.to_string()));
        let error = DeviceError::new(ErrorClass::Driver, e.to_string());
        state
            .equipment
            .gate()
            .record_outcome(&authorization.command, &OpOutcome::Failed(error));
        return Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "capture_attempt_store_failed",
            format!("Could not record capture attempt: {e}"),
        ));
    }
    state
        .equipment
        .gate()
        .record_executed(&authorization.command, Vec::new());

    let result = run_capture(
        &state,
        &capture_id,
        &frame_id,
        &capture_type,
        &params,
        &mut link,
    )
    .await;
    // The outcome stage of the audit (H21). A failure that left the camera
    // in an uncertain state is an unknown outcome, not a clean failure.
    let outcome = match &result {
        Ok(_) => OpOutcome::Succeeded,
        Err(err) => {
            let error = DeviceError::new(capture_error_class(err.status), err.detail.clone());
            if state.camera_runtime.read().unwrap().activity == CameraActivity::Error {
                OpOutcome::Unknown(error)
            } else {
                OpOutcome::Failed(error)
            }
        }
    };
    state
        .equipment
        .gate()
        .record_outcome(&authorization.command, &outcome);
    let window_start = link.window_start;
    drop(link);
    drop(authorization);

    match result {
        Ok(image) => {
            finish_capture_runtime(&state, None);
            // Committed: the automatic plate-solve rules may want this frame.
            // Any solve runs in its own task, after the capture has returned.
            // The post-slew rule compares the exposure's start, which is the
            // window's (a stream frame's timestamp is its arrival).
            let exposure_started_at = window_start
                .map(|start| start.to_rfc3339())
                .unwrap_or_else(|| image.metadata.timestamp.clone());
            crate::mount::auto_solve::frame_archived(
                &state,
                &image.id,
                &capture_type,
                &exposure_started_at,
            );
            Ok(image)
        }
        Err(err) => {
            tracing::error!("Capture {capture_id} failed: {}", err.detail);
            state
                .capture_store
                .fail_attempt(state.local_store.pool(), &capture_id, &err.detail)
                .await;
            finish_capture_runtime(&state, Some(err.detail.clone()));
            Err(ApiError::new(
                err.status,
                capture_error_code(err.status),
                err.detail,
            ))
        }
    }
}

/// The failure class of a capture error, for the gate's outcome audit.
fn capture_error_class(status: StatusCode) -> ErrorClass {
    match status {
        StatusCode::PRECONDITION_FAILED => ErrorClass::NotConnected,
        StatusCode::UNPROCESSABLE_ENTITY | StatusCode::BAD_REQUEST => ErrorClass::InvalidValue,
        StatusCode::CONFLICT => ErrorClass::InvalidOperation,
        StatusCode::GATEWAY_TIMEOUT => ErrorClass::Timeout,
        StatusCode::UNSUPPORTED_MEDIA_TYPE => ErrorClass::Unsupported,
        _ => ErrorClass::Driver,
    }
}

/// One capture's link to the equipment layer: the exposure hooks and what
/// the window assembly needs to know about the request.
struct CaptureLink {
    hooks: equipment::CaptureHooks,
    input: equipment::AssemblyInput,
    /// The committed frame's window start (H1): the earliest its exposure
    /// can have begun. A stream frame's `metadata.timestamp` is its
    /// arrival, after the exposure ended.
    window_start: Option<chrono::DateTime<chrono::Utc>>,
}

impl CaptureLink {
    /// The frame's equipment record from the window of `interval` (rings and
    /// journal only; no device is called, D7).
    fn assemble(&self, state: &AppState, interval: &ExposureInterval) -> CaptureEquipment {
        equipment::assemble(
            self.hooks.hub(),
            state.equipment_ctx.guider_windows().as_ref(),
            interval,
            &self.input,
        )
    }

    /// After the commit: `exposure_completed{frame_id}` (H17), then the
    /// rewrite of the window row once it is final (D7) and PHD2's
    /// per-exposure row (H9).
    fn committed(
        &mut self,
        state: &AppState,
        frame_id: &str,
        interval: &ExposureInterval,
        recorded: &CaptureEquipment,
    ) {
        self.window_start = Some(interval.start);
        self.hooks.exposure_completed(Some(frame_id), interval);
        let mut input = self.input.clone();
        input.frame_id = frame_id.to_string();
        equipment::spawn_finaliser(
            state,
            equipment::FinalisePlan {
                input,
                interval: interval.clone(),
                finalised_at_commit: recorded.row.finalised,
            },
        );
    }
}

/// The exposure-relevant settings a control write changed, under the keys
/// `exposure_settings_changed` uses. `None` for controls that do not change
/// the recorded signal (cooler, fan, viewfinder, capture target, ...).
fn exposure_setting(id: OlsCamOptionId, value: f64) -> Option<(String, serde_json::Value)> {
    use OlsCamOptionId::*;
    let (key, value) = match id {
        Exp => ("exposure_s".to_string(), value / 1000.0),
        Gain => ("gain".to_string(), value),
        BlackLevel => ("offset".to_string(), value),
        Iso => ("iso_choice".to_string(), value),
        Shutter => ("shutter_choice".to_string(), value),
        AutoExp | AutoWb | Wb | WbR | WbB | Gamma | Brightness | Contrast | AverageBin
        | ConvGainHcg | ConvGainHdr | LowNoise | HighFullwell | Zoom => {
            (option_name(id).to_string(), value)
        }
        _ => return None,
    };
    value.is_finite().then(|| (key, serde_json::json!(value)))
}

fn capture_error_code(status: StatusCode) -> &'static str {
    match status {
        StatusCode::PRECONDITION_FAILED => "camera_not_ready",
        StatusCode::UNPROCESSABLE_ENTITY | StatusCode::BAD_REQUEST => "invalid_capture_settings",
        StatusCode::CONFLICT => "camera_state_conflict",
        StatusCode::GATEWAY_TIMEOUT => "capture_timeout",
        StatusCode::UNSUPPORTED_MEDIA_TYPE => "capture_format_unsupported",
        StatusCode::BAD_GATEWAY => "camera_hardware_error",
        StatusCode::SERVICE_UNAVAILABLE => "capture_archive_unavailable",
        _ => "capture_failed",
    }
}

fn finish_capture_runtime(state: &AppState, error: Option<String>) {
    let streaming = *state.streaming.lock().unwrap();
    let mut runtime = state.camera_runtime.write().unwrap();
    runtime.activity = if runtime.connection_id.is_none() {
        CameraActivity::Disconnected
    } else if runtime.activity == CameraActivity::Error {
        CameraActivity::Error
    } else if streaming {
        CameraActivity::Streaming
    } else {
        CameraActivity::Idle
    };
    runtime.operation_id = None;
    runtime.client_request_id = None;
    runtime.bulb = Default::default();
    runtime.exposure_started_at = None;
    runtime.exposure_duration_s = None;
    runtime.last_error = error;
}

fn mark_capture_processing(state: &AppState) {
    let mut runtime = state.camera_runtime.write().unwrap();
    if runtime.activity == CameraActivity::Exposing {
        runtime.activity = CameraActivity::Processing;
        runtime.exposure_started_at = None;
    }
}

/// A failed native acquisition can include a shutter trigger whose response
/// was lost. The current ABI cannot prove quiescence for that error path, so
/// only a reconnect may clear it; early policy/storage validation is separate.
struct CapturePanicGuard<'a>(&'a std::sync::RwLock<crate::state::CameraRuntimeState>);

impl Drop for CapturePanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let mut runtime = self.0.write().unwrap_or_else(|poison| poison.into_inner());
            let capture_id = runtime
                .operation_id
                .clone()
                .unwrap_or_else(|| "unidentified".into());
            mark_capture_outcome_uncertain(
                &mut runtime,
                &capture_id,
                "acquisition task panicked; a daemon restart may be required",
            );
            // Preserve the explicit error state even if the panic originated
            // while this runtime lock was held. Other poisoned hardware locks
            // still require a daemon restart.
            self.0.clear_poison();
        }
    }
}

fn mark_capture_outcome_uncertain(
    runtime: &mut crate::state::CameraRuntimeState,
    capture_id: &str,
    error: impl std::fmt::Display,
) -> String {
    let detail = format!(
        "Capture {capture_id} failed without a confirmed idle outcome: {error}. Disconnect and reconnect before another exposure"
    );
    runtime.activity = CameraActivity::Error;
    runtime.last_error = Some(detail.clone());
    detail
}

/// Internal error carrying both the HTTP status and a message worth recording.
struct CaptureError {
    status: StatusCode,
    detail: String,
}

impl CaptureError {
    fn new(status: StatusCode, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
        }
    }
}

async fn run_capture(
    state: &AppState,
    capture_id: &str,
    frame_id: &str,
    capture_type: &str,
    params: &CaptureParams,
    link: &mut CaptureLink,
) -> Result<ImageData, CaptureError> {
    let mut warnings: Vec<String> = Vec::new();

    // Validate before querying or commanding hardware. Acknowledgement alone
    // cannot bypass the pending archive durability qualification.
    validate_retention_policy(params.retention_policy)
        .map_err(|reason| CaptureError::new(StatusCode::UNPROCESSABLE_ENTITY, reason))?;

    if !params.exposure.is_finite() || params.exposure <= 0.0 {
        return Err(CaptureError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Exposure must be a finite value greater than zero seconds",
        ));
    }

    // Reserve before camera controls or any trigger. Queue failure therefore
    // cannot create an exposure whose native bytes have nowhere to go.
    let archive = state
        .capture_archive
        .reserve()
        .map_err(|error| CaptureError::new(StatusCode::SERVICE_UNAVAILABLE, error.to_string()))?;

    // ─── 1. Confirm the camera can take a real still ───
    let (supports_still, camera_name) = {
        let cam_lock = state.camera.lock().unwrap();
        let camera = cam_lock.as_ref().ok_or_else(|| {
            CaptureError::new(StatusCode::PRECONDITION_FAILED, "No camera connected")
        })?;
        (
            camera.supports_still_capture(),
            camera.name().unwrap_or_else(|_| "Unknown".to_string()),
        )
    };

    if !supports_still {
        // Sensor cameras (ASI/SVBony/ToupTek) have no separate still path; the
        // stream *is* the acquisition. Handled separately below rather than
        // pretending the DSLR path applies.
        return capture_from_stream(
            state,
            capture_id,
            frame_id,
            capture_type,
            params,
            warnings,
            archive,
            link,
        )
        .await;
    }

    if params.binning.unwrap_or(1) != 1 {
        return Err(CaptureError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "This dedicated-still camera does not expose hardware binning",
        ));
    }
    let applied_offset = {
        let cam_lock = state.camera.lock().unwrap();
        let camera = cam_lock.as_ref().ok_or_else(|| {
            CaptureError::new(StatusCode::PRECONDITION_FAILED, "No camera connected")
        })?;
        let options = camera.supported_options().map_err(|error| {
            CaptureError::new(
                StatusCode::BAD_GATEWAY,
                format!("Could not list camera controls: {error}"),
            )
        })?;
        apply_offset(camera, &options, params.offset).map_err(|status| {
            CaptureError::new(
                status,
                "Requested offset is not supported or could not be verified",
            )
        })?
    };

    // ─── 2. Take the exposure ───
    //
    // libgphoto2 is blocking and a full-frame download over USB 2.0 takes
    // seconds. Running it on an Axum worker would stall every other request
    // for the duration.
    let camera_arc = state.camera.clone();
    let exposure = params.exposure;
    let sensitivity = params.gain.map(|g| g as f64);
    // The `exposing` busy flag and `exposure_started` cover the trigger
    // through the return of the still (exposure and download).
    link.hooks
        .exposure_started(AcquisitionPath::Still, params.exposure, None);
    let signal = state.camera_runtime.read().unwrap().bulb.clone();
    let still = tokio::task::spawn_blocking(move || {
        let cam_lock = camera_arc.lock().unwrap();
        let camera = cam_lock
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Camera disconnected before the exposure started"))?;
        camera.capture_still(exposure, sensitivity, &signal)
    })
    .await;
    link.hooks.exposure_ended();
    let native = still
        .map_err(|e| {
            CaptureError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                mark_capture_outcome_uncertain(
                    &mut state.camera_runtime.write().unwrap(),
                    capture_id,
                    format!("capture task panicked: {e}"),
                ),
            )
        })?
        .map_err(|e| {
            CaptureError::new(
                StatusCode::BAD_GATEWAY,
                mark_capture_outcome_uncertain(
                    &mut state.camera_runtime.write().unwrap(),
                    capture_id,
                    e,
                ),
            )
        })?;

    let (mut capture, handle) = native;
    let aborted = state.camera_runtime.read().unwrap().bulb.aborted();
    mark_capture_processing(state);
    let retention = RetentionDecision::retaining(true);
    if capture.bundle["event_complete"] != true
        || capture.bundle["completion_grace_complete"] != true
    {
        let mut runtime = state.camera_runtime.write().unwrap();
        runtime.activity = CameraActivity::Error;
        runtime.last_error = Some(format!("Capture {capture_id} did not establish event completion; reconnect before another exposure"));
    }
    if capture.assets.is_empty() {
        if capture.shutter_label.eq_ignore_ascii_case("bulb") {
            return Err(CaptureError::new(
                StatusCode::BAD_GATEWAY,
                format!(
                    "Bulb capture {capture_id} produced no files. Shutter closure is unconfirmed. \
                     Switch the camera off and reconnect. Native outcome: {}",
                    capture.bundle
                ),
            ));
        }
        return Err(CaptureError::new(StatusCode::BAD_GATEWAY, format!(
            "Capture {capture_id} produced no recoverable bytes; camera files were not deleted. Native outcome: {}",
            capture.bundle,
        )));
    }

    let exposure_error_stops =
        crate::hardware::dslr_controls::stops_from(params.exposure, capture.applied_exposure_s);
    if aborted {
        warnings.push(format!(
            "Exposure ended early by Abort after {:.2} s of {} s.",
            capture.applied_exposure_s, params.exposure
        ));
    } else if exposure_error_stops.is_finite() && exposure_error_stops.abs() >= 0.25 {
        warnings.push(format!(
            "Camera delivered {:.4}s for a {:.4}s request ({:+.2} stops)",
            capture.applied_exposure_s, params.exposure, exposure_error_stops
        ));
    }
    if capture.applied_sensitivity <= 0.0 && params.gain.is_some() {
        warnings.push("Camera reported no numeric ISO; gain was not applied".to_string());
    }

    // The settings the body applied (exposure_settings_changed on a change).
    let runtime_now = state.camera_runtime.read().unwrap().clone();
    let applied = BTreeMap::from([
        (
            "exposure_s".to_string(),
            serde_json::json!(capture.applied_exposure_s),
        ),
        (
            "iso".to_string(),
            serde_json::json!(
                (capture.applied_sensitivity > 0.0).then_some(capture.applied_sensitivity)
            ),
        ),
        (
            "shutter".to_string(),
            serde_json::json!(
                (!capture.shutter_label.is_empty()).then(|| capture.shutter_label.clone())
            ),
        ),
    ]);
    equipment::settings_applied(
        link.hooks.hub(),
        &runtime_now,
        applied,
        "capture",
        Some(capture_id),
    );

    // The equipment window of the trigger bracket (H1, D7): FITS keywords,
    // the verified filter and the focuser position come from it.
    let interval = ExposureInterval::still(
        capture.started_at,
        capture.completed_at,
        capture.applied_exposure_s,
        link.hooks.clock_quality(AcquisitionPath::Still),
    );
    let recorded = link.assemble(state, &interval);
    warnings.extend(recorded.warnings.iter().cloned());

    // ─── 3. Sensor temperature, with its provenance ───
    let (temperature, temperature_state, temperature_source) =
        read_temperature_blocking(state).await;

    // ─── 4. Assemble the bundle ───
    let mut assets: Vec<crate::storage::capture_store::PendingAsset> = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut analysis_state = serde_json::json!({"state": "pending", "reason": "No complete supported sensor decode is available", "training_label_eligible": false});

    for (index, native_asset) in capture.assets.iter().enumerate() {
        let role = match native_asset.role() {
            "camera_jpeg" => crate::storage::capture_store::AssetRole::CameraJpeg,
            _ => crate::storage::capture_store::AssetRole::NativeRaw,
        };
        // Multiple same-extension assets must not overwrite each other.
        let filename = format!("image-{index}.{}", native_asset.extension);
        assets.push(
            crate::storage::capture_store::PendingAsset::new(
                role,
                filename,
                native_asset.media_type(),
                native_asset.bytes.clone(),
            )
            .with_original_filename(
                std::path::Path::new(&native_asset.camera_path)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| native_asset.camera_path.clone()),
            )
            .with_provenance(serde_json::json!({
                "camera_path": native_asset.camera_path,
                "bundle_complete": capture.bundle_complete,
                "native_bundle": capture.bundle,
            })),
        );
    }

    // Derive a FITS from the primary asset. Deliberately non-fatal: a durably
    // saved CR3 *is* the exposure, and losing a derivation we can redo later
    // must never discard the original.
    if let Some(primary) = capture.primary().filter(|_| capture.bundle_complete) {
        let primary_index = capture
            .assets
            .iter()
            .position(|asset| std::ptr::eq(asset, primary))
            .unwrap();
        let meta = crate::fits::FitsMeta {
            exposure_s: capture.applied_exposure_s,
            gain: capture.applied_sensitivity.max(0.0) as u32,
            temperature_c: temperature.unwrap_or(f64::NAN),
            binning: params.binning.unwrap_or(1),
            instrument: camera_name.clone(),
            date_obs: unix_to_rfc3339(capture.started_at),
            iso: (capture.applied_sensitivity > 0.0).then_some(capture.applied_sensitivity),
            shutter_label: (!capture.shutter_label.is_empty())
                .then(|| capture.shutter_label.clone()),
            source_file: Some(format!("image-{primary_index}.{}", primary.extension)),
            // Filled in by the decoder, which is the only thing that knows
            // the body's black and saturation levels.
            calibration: None,
        };
        let cards = recorded.cards.clone();
        let extension = primary.extension.clone();
        // The archival copy already belongs to PendingAsset. Move the native
        // buffer into the decoder instead of making a third RAW-sized copy.
        let bytes = std::mem::take(&mut capture.assets[primary_index].bytes);
        let primary = &capture.assets[primary_index];
        let started = Instant::now();
        let derived = tokio::task::spawn_blocking(move || {
            crate::fits::fits_from_source(&bytes, &extension, &meta, &cards)
        })
        .await;
        tracing::info!(
            "Capture {capture_id}: derivation took {:?}",
            started.elapsed()
        );
        match derived {
            Err(e) => warnings.push(format!("FITS worker failed ({e}); native file preserved")),
            Ok(Ok(Some(fits))) => {
                width = fits.width;
                height = fits.height;
                if let Some(reason) = fits.analysis_pending_reason.as_ref() {
                    warnings.push(format!("Scientific analysis pending: {reason}"));
                    analysis_state = serde_json::json!({"state": "pending", "reason": reason, "training_label_eligible": false});
                } else {
                    analysis_state = serde_json::json!({"state": "computational_baseline", "descriptor": "analysis/analysis.json", "training_label_eligible": false, "qualification": "optical_and_offline_loader_pending"});
                }

                // Everything the decoder chose not to apply. Recorded so a
                // calibration step can apply it later, and so a frame can be
                // reproduced from the archive alone — none of it is recoverable
                // from the FITS pixels, and cam_mul is not recoverable at all.
                let mut decode_provenance = serde_json::json!({
                    "producer": concat!("achernar-daemon ", env!("CARGO_PKG_VERSION")),
                    "decoder": fits.decoder,
                });
                if let Some(info) = fits.raw_info.as_ref() {
                    decode_provenance["raw"] = serde_json::json!({
                        "make": info.make,
                        "model": info.model,
                        "black_level": info.black_level,
                        "cblack": info.cblack,
                        "cblack_pattern": info.cblack_pattern,
                        "black_level_complete": info.black_level_is_complete(),
                        "white_level": info.white_level,
                        "cam_mul": info.cam_mul,
                        "bayer": format!("{:?}", info.bayer),
                        "decoder_metadata": info.decoder_metadata,
                        // Stated explicitly so a reader never has to infer it
                        // from the absence of a field.
                        "black_subtracted": false,
                        "scaled": false,
                        "white_balance_applied": false,
                    });
                    if !info.black_level_is_complete() {
                        warnings.push(format!(
                            "{} {} reports an incomplete {}x{} black-level table; calibration is unavailable.",
                            info.make, info.model, info.cblack_pattern[0], info.cblack_pattern[1]
                        ));
                    }
                    if info.bayer == crate::hardware::ols_ffi::OlsBayerType::Na {
                        warnings.push("Decoder found no Bayer pattern; scientific analysis is unavailable because monochrome cannot be inferred from missing CFA metadata".to_string());
                    }
                }

                assets.push(
                    crate::storage::capture_store::PendingAsset::new(
                        crate::storage::capture_store::AssetRole::SensorFits,
                        "image.fits",
                        "application/fits",
                        fits.bytes,
                    )
                    .derived_from_asset(
                        if primary.role() == "camera_jpeg" {
                            crate::storage::capture_store::AssetRole::CameraJpeg
                        } else {
                            crate::storage::capture_store::AssetRole::NativeRaw
                        },
                        format!("image-{primary_index}.{}", primary.extension),
                    )
                    .with_dimensions(fits.width as i64, fits.height as i64, fits.bit_depth as i64)
                    .with_provenance(decode_provenance),
                );
                assets.extend(fits.analysis_assets);
            }
            Ok(Ok(None)) => {
                warnings.push(format!(
                    "No FITS derived: .{} needs a decoder this build does not have. \
                     The native file is preserved and can be converted later.",
                    primary.extension
                ));
            }
            Ok(Err(e)) => {
                warnings.push(format!(
                    "FITS derivation failed ({e}); native file preserved"
                ));
            }
        }
    }

    // ─── 5. Commit ───
    let pending = crate::storage::capture_store::PendingCapture {
        capture_id: capture_id.to_string(),
        frame_id: frame_id.to_string(),
        session_id: params.session_id.clone(),
        rig_id: state.rig_id.clone(),
        camera_name: Some(camera_name),
        driver_name: state.camera_runtime.read().unwrap().driver_id.clone(),
        capture_type: capture_type.to_string(),
        exposure_started_at: capture.started_at,
        exposure_completed_at: capture.completed_at,
        requested_exposure_s: params.exposure,
        requested_gain: params.gain.map(|g| g as f64),
        applied_exposure_s: capture.applied_exposure_s,
        iso: (capture.applied_sensitivity > 0.0).then_some(capture.applied_sensitivity),
        shutter_label: (!capture.shutter_label.is_empty()).then(|| capture.shutter_label.clone()),
        offset_val: applied_offset.map(|value| value.round() as i64),
        binning: 1,
        filter_name: recorded.filter_name.clone(),
        focuser_position: recorded.focuser_position,
        temperature,
        temperature_source,
        temperature_state,
        acquisition: serde_json::json!({
            "shutter_label": capture.shutter_label,
            "iso_label": capture.iso_label,
            "aborted": aborted,
            "measured_duration_s": capture.exposure_duration_s(),
            "asset_count": capture.assets.len(),
            "retention": retention,
            "bundle": capture.bundle,
            "analysis": analysis_state,
            "quality": if capture.bundle_complete { serde_json::json!({"training_label_eligible": false, "acquisition_domain": "unqualified_sensor_analysis"}) } else {
                serde_json::json!({"training_label_eligible": false, "acquisition_domain": "incomplete_native_capture"})
            },
            "equipment": recorded.block,
        }),
        assets,
    };

    let committed = archive.persist(pending).await.map_err(|e| {
        CaptureError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("persist capture: {e}"),
        )
    })?;
    link.committed(state, &committed.frame_id, &interval, &recorded);

    // Release bridge buffers without deleting camera files. A local commit
    // does not authorize reclamation or establish a retained second copy.
    drop(handle);

    if !capture.bundle_complete {
        return Err(CaptureError::new(StatusCode::BAD_GATEWAY, format!(
            "Capture {} was incomplete. Recovered bytes were archived as frame {} at {}; camera originals were not deleted. Native outcome: {}",
            committed.capture_id, committed.frame_id, committed.relative_dir, capture.bundle,
        )));
    }

    // Build the asset list once; `legacy_path` needs it before ImageData is
    // constructed, and `committed.assets` is consumed by the conversion.
    let asset_infos: Vec<CapturedAssetInfo> = committed
        .assets
        .into_iter()
        .map(|a| CapturedAssetInfo {
            role: a.role,
            media_type: a.media_type,
            relative_path: a.relative_path,
            byte_length: a.byte_length,
            sha256: a.sha256,
        })
        .collect();
    let legacy = legacy_path(&asset_infos);

    Ok(ImageData {
        client_request_id: params.client_request_id.clone(),
        capture_id: committed.capture_id,
        id: committed.frame_id,
        session_id: committed.session_id,
        status: committed.status.into(),
        width,
        height,
        relative_dir: committed.relative_dir,
        assets: asset_infos,
        path: legacy,
        retention,
        metadata: ImageMetadata {
            aborted,
            exposure: capture.applied_exposure_s,
            requested_exposure: params.exposure,
            exposure_error_stops: if exposure_error_stops.is_finite() {
                exposure_error_stops
            } else {
                0.0
            },
            gain: capture.applied_sensitivity.max(0.0) as u32,
            iso: (capture.applied_sensitivity > 0.0).then_some(capture.applied_sensitivity),
            shutter: (!capture.shutter_label.is_empty()).then(|| capture.shutter_label.clone()),
            temperature,
            temperature_state: temperature_state_name(temperature_state).to_string(),
            timestamp: unix_to_rfc3339(capture.started_at),
            completed_at: unix_to_rfc3339(capture.completed_at),
            warnings,
        },
        equipment: Some(recorded.summary()),
    })
}

/// Acquisition path for sensor cameras that have no separate still operation
/// (ASI, SVBony, ToupTek, the SV105): the stream *is* the exposure.
///
/// Still avoids the old defect — it applies the settings, discards the first
/// post-write frame as potentially already in flight, then waits for the next
/// frame in the same stream generation. It fails rather than substituting a
/// stale frame.
/// A capture that cannot prove which exposure it returned is not a capture.
#[allow(clippy::too_many_arguments)]
async fn capture_from_stream(
    state: &AppState,
    capture_id: &str,
    frame_id: &str,
    capture_type: &str,
    params: &CaptureParams,
    mut warnings: Vec<String>,
    archive: ArchiveReservation,
    link: &mut CaptureLink,
) -> Result<ImageData, CaptureError> {
    if !*state.streaming.lock().unwrap() {
        return Err(CaptureError::new(
            StatusCode::PRECONDITION_FAILED,
            "This camera captures through its stream; start the stream first",
        ));
    }

    let stream_generation = state.current_camera_generation();
    let runtime = state.camera_runtime.read().unwrap().clone();
    let active_format_index = runtime.active_format_index.ok_or_else(|| {
        CaptureError::new(
            StatusCode::PRECONDITION_FAILED,
            "The active stream has no recorded format; stop and restart it",
        )
    })?;

    // Baseline before settings are applied. The gate below rejects both this
    // counter and the first counter after it, covering an exposure already in
    // flight while the hardware accepted the writes. The frame it accepts
    // began after the first rejected one ended, so after this read: the
    // exposure window starts no earlier than `capture_began_at` (H1). The
    // time is taken here, not after the writes, because that first frame
    // can arrive while they run.
    let capture_began_at = unix_now();
    let baseline = state
        .latest_frame
        .lock()
        .unwrap()
        .as_ref()
        .map(|f| f.frame_counter);

    let (applied_exposure, applied_gain, applied_offset, camera_name, actual_binning, controls) = {
        let cam_lock = state.camera.lock().unwrap();
        let camera = cam_lock.as_ref().ok_or_else(|| {
            CaptureError::new(StatusCode::PRECONDITION_FAILED, "No camera connected")
        })?;
        let formats = camera.formats().map_err(|error| {
            CaptureError::new(
                StatusCode::BAD_GATEWAY,
                format!("Could not read camera formats: {error}"),
            )
        })?;
        let active_format = formats.get(active_format_index).ok_or_else(|| {
            CaptureError::new(
                StatusCode::CONFLICT,
                "The active stream format is no longer reported by the camera",
            )
        })?;
        let actual_binning = active_format.bin.max(1) as u32;
        if let Some(requested) = params.binning {
            if requested != actual_binning {
                return Err(CaptureError::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!(
                        "Capture requested {requested}x binning, but active format \
                         {active_format_index} is {actual_binning}x; select the matching \
                         format before capture"
                    ),
                ));
            }
        }
        let options = camera.supported_options().map_err(|e| {
            CaptureError::new(StatusCode::BAD_GATEWAY, format!("list options: {e}"))
        })?;
        let exposure = apply_exposure(camera, &options, params.exposure, &mut warnings)
            .map_err(|s| CaptureError::new(s, "Failed to apply the requested exposure"))?;
        let gain = apply_gain(camera, &options, params.gain, &mut warnings)
            .map_err(|s| CaptureError::new(s, "Failed to apply the requested gain"))?;
        let offset = apply_offset(camera, &options, params.offset).map_err(|status| {
            CaptureError::new(
                status,
                "Requested offset is not supported or could not be verified",
            )
        })?;
        if let Some(temp) = params.temperature {
            if options.contains(&OlsCamOptionId::CoolerTarget) {
                if let Err(e) = camera.set_parameter(OlsCamOptionId::CoolerTarget, temp) {
                    warnings.push(format!("Cooler setpoint rejected: {e}"));
                }
            }
        }
        // Which of the applied values are readbacks of a real control (a
        // camera without one reports a placeholder that is not a setting).
        let controls = (
            options.contains(&OlsCamOptionId::Exp) || options.contains(&OlsCamOptionId::Shutter),
            options.contains(&OlsCamOptionId::Gain) || options.contains(&OlsCamOptionId::Iso),
        );
        (
            exposure,
            gain,
            offset,
            camera.name().unwrap_or_else(|_| "Unknown".to_string()),
            actual_binning,
            controls,
        )
    };

    let actual_exposure_s = applied_exposure.value;
    // The settings now on the stream (exposure_settings_changed on a change).
    let mut applied = BTreeMap::from([("binning".to_string(), serde_json::json!(actual_binning))]);
    if controls.0 {
        applied.insert("exposure_s".into(), serde_json::json!(actual_exposure_s));
    }
    if controls.1 {
        applied.insert("gain".into(), serde_json::json!(applied_gain.value));
    }
    if let Some(offset) = applied_offset {
        applied.insert("offset".into(), serde_json::json!(offset));
    }
    equipment::settings_applied(
        link.hooks.hub(),
        &runtime,
        applied,
        "capture",
        Some(capture_id),
    );
    // The accepted frame is exposed after the settings were applied: the
    // `exposing` busy flag is held from here until it arrives.
    link.hooks.exposure_started(
        AcquisitionPath::Stream,
        actual_exposure_s,
        Some(stream_generation),
    );

    // Two exposures plus slack: the in-flight exposure must finish and be
    // discarded before a frame taken under the new settings can arrive.
    let timeout = Duration::from_secs_f64((actual_exposure_s * 3.0 + 20.0).clamp(20.0, 900.0));
    let deadline = Instant::now() + timeout;
    let mut fresh_gate = FreshFrameGate::new(baseline);
    // When each frame of this generation arrived (OLS's host-clock stamp):
    // the accepted frame's arrival, and the stream's frame period when two
    // consecutive frames were seen, bound its exposure window (H3 rule for
    // `host_arrival`). The same stamp is the frame's DATE-OBS.
    let mut arrivals = FrameArrivals::default();
    let (frame, arrived_at) = loop {
        {
            let guard = state.latest_frame.lock().unwrap();
            if let Some(f) = guard.as_ref() {
                if f.stream_generation == stream_generation {
                    let arrived_at =
                        arrivals.observe(f.frame_counter, f.unix_timestamp, unix_now());
                    if fresh_gate.accepts(f.frame_counter) {
                        break (f.clone(), arrived_at);
                    }
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(CaptureError::new(
                StatusCode::GATEWAY_TIMEOUT,
                format!(
                    "No frame taken under the requested settings arrived within {:.0}s",
                    timeout.as_secs_f64()
                ),
            ));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    let completed_at = unix_now();
    link.hooks.exposure_ended();
    mark_capture_processing(state);

    // The equipment window: from `arrival - (exposure + frame interval)`, or
    // from when this capture began if that is later, to the arrival, by the
    // host clock (H1, D7).
    let interval = ExposureInterval::stream(
        arrived_at,
        actual_exposure_s,
        arrivals.interval_s(),
        link.hooks.clock_quality(AcquisitionPath::Stream),
    )
    .not_before(capture_began_at);
    let recorded = link.assemble(state, &interval);
    warnings.extend(recorded.warnings.iter().cloned());

    let (temperature, temperature_state, temperature_source) =
        read_temperature_blocking(state).await;

    let meta = crate::fits::FitsMeta {
        exposure_s: actual_exposure_s,
        gain: applied_gain.value.max(0.0) as u32,
        temperature_c: temperature.unwrap_or(f64::NAN),
        binning: actual_binning,
        instrument: camera_name.clone(),
        date_obs: unix_to_rfc3339(frame.unix_timestamp),
        iso: applied_gain.label.as_ref().map(|_| applied_gain.value),
        shutter_label: applied_exposure.label.clone(),
        source_file: None,
        // Stream frames come through the driver's own pipeline, which does not
        // report a black or saturation level. Asserting one here would be a
        // guess written into a file that reads like a measurement.
        calibration: None,
    };
    let fits_bytes =
        crate::fits::encode_capture_with(&frame, &meta, &recorded.cards).map_err(|e| {
            CaptureError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("encode FITS: {e}"),
            )
        })?;

    let bit_depth = stream_frame_bit_depth(frame.format).ok_or_else(|| {
        CaptureError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            format!("Stream format {:?} cannot be persisted", frame.format),
        )
    })?;

    // This FITS is produced by the daemon from the driver's stream bytes. It is
    // canonical for this sensor capture, but it is not a camera-authored RAW
    // container and must not be labelled/uploaded as one.
    let mut assets = vec![crate::storage::capture_store::PendingAsset::new(
        crate::storage::capture_store::AssetRole::SensorFits,
        "image.fits",
        "application/fits",
        fits_bytes,
    )
    .with_dimensions(frame.width as i64, frame.height as i64, bit_depth)
    .with_provenance(serde_json::json!({
        "producer": concat!("achernar-daemon ", env!("CARGO_PKG_VERSION")),
        "stream_format": format!("{:?}", frame.format),
        "source": "driver_stream",
        "note": "sensor camera: no separate still path; daemon encoded the selected stream frame as FITS",
    }))];
    let derived = frame
        .analysis_sensor_descriptor()
        .map_err(|error| anyhow::anyhow!(error.to_string()))
        .and_then(|descriptor| {
            crate::processing::debayer::analyze(&crate::processing::debayer::SensorFrame {
                descriptor,
                data: &frame.data,
                masks: Default::default(),
            })
        })
        .and_then(|analysis| {
            crate::storage::analysis_assets::analysis_assets(
                &analysis,
                "image.fits",
                &assets[0].bytes,
                &frame.data,
            )
        });
    let analysis_state = match derived {
        Ok(derived_assets) => {
            assets.extend(derived_assets);
            serde_json::json!({"state": "computational_baseline", "descriptor": "analysis/analysis.json", "training_label_eligible": false, "qualification": "optical_and_offline_loader_pending"})
        }
        Err(error) => {
            warnings.push(format!("Scientific analysis pending: {error}"));
            serde_json::json!({"state": "pending", "reason": error.to_string(), "training_label_eligible": false})
        }
    };

    let pending = crate::storage::capture_store::PendingCapture {
        capture_id: capture_id.to_string(),
        frame_id: frame_id.to_string(),
        session_id: params.session_id.clone(),
        rig_id: state.rig_id.clone(),
        camera_name: Some(camera_name),
        driver_name: runtime.driver_id.clone(),
        capture_type: capture_type.to_string(),
        exposure_started_at: frame.unix_timestamp,
        exposure_completed_at: completed_at,
        requested_exposure_s: params.exposure,
        requested_gain: params.gain.map(|g| g as f64),
        applied_exposure_s: actual_exposure_s,
        iso: applied_gain.label.as_ref().map(|_| applied_gain.value),
        shutter_label: applied_exposure.label.clone(),
        offset_val: applied_offset.map(|value| value.round() as i64),
        binning: actual_binning as i64,
        filter_name: recorded.filter_name.clone(),
        focuser_position: recorded.focuser_position,
        temperature,
        temperature_source,
        temperature_state,
        acquisition: serde_json::json!({
            "stream_generation": frame.stream_generation,
            "frame_counter": frame.frame_counter,
            "baseline_frame_counter": baseline,
            "stream_format": format!("{:?}", frame.format),
            "active_format_index": active_format_index,
            "requested_binning": params.binning,
            "applied_binning": actual_binning,
            "requested_offset": params.offset,
            "applied_offset": applied_offset,
            "retention": RetentionDecision::retaining(frame.source.is_some()),
            "analysis": analysis_state,
            "quality": {"training_label_eligible": false, "acquisition_domain": "unqualified_sensor_analysis"},
            "equipment": recorded.block,
        }),
        assets,
    };

    let committed = archive.persist(pending).await.map_err(|e| {
        CaptureError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("persist capture: {e}"),
        )
    })?;
    link.committed(state, &committed.frame_id, &interval, &recorded);

    // Build the asset list once; `legacy_path` needs it before ImageData is
    // constructed, and `committed.assets` is consumed by the conversion.
    let asset_infos: Vec<CapturedAssetInfo> = committed
        .assets
        .into_iter()
        .map(|a| CapturedAssetInfo {
            role: a.role,
            media_type: a.media_type,
            relative_path: a.relative_path,
            byte_length: a.byte_length,
            sha256: a.sha256,
        })
        .collect();
    let legacy = legacy_path(&asset_infos);

    Ok(ImageData {
        client_request_id: params.client_request_id.clone(),
        capture_id: committed.capture_id,
        id: committed.frame_id,
        session_id: committed.session_id,
        status: committed.status.into(),
        width: frame.width as u32,
        height: frame.height as u32,
        relative_dir: committed.relative_dir,
        assets: asset_infos,
        path: legacy,
        retention: RetentionDecision::retaining(frame.source.is_some()),
        metadata: ImageMetadata {
            aborted: false,
            exposure: actual_exposure_s,
            requested_exposure: params.exposure,
            exposure_error_stops: 0.0,
            gain: applied_gain.value.max(0.0) as u32,
            iso: applied_gain.label.as_ref().map(|_| applied_gain.value),
            shutter: applied_exposure.label,
            temperature,
            temperature_state: temperature_state_name(temperature_state).to_string(),
            timestamp: unix_to_rfc3339(frame.unix_timestamp),
            completed_at: unix_to_rfc3339(completed_at),
            warnings,
        },
        equipment: Some(recorded.summary()),
    })
}

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn unix_to_rfc3339(unix_seconds: f64) -> String {
    let secs = unix_seconds.trunc() as i64;
    let nanos = ((unix_seconds - unix_seconds.trunc()) * 1e9).round() as u32;
    chrono::DateTime::from_timestamp(secs, nanos.min(999_999_999))
        .unwrap_or_else(chrono::Utc::now)
        .to_rfc3339()
}

fn temperature_state_name(state: crate::storage::capture_store::TemperatureState) -> &'static str {
    use crate::storage::capture_store::TemperatureState::*;
    match state {
        Measured => "measured",
        Estimated => "estimated",
        Missing => "missing",
    }
}

/// A camera temperature reading: the value, how it was obtained, its source.
pub(crate) type TemperatureRead = (
    Option<f64>,
    crate::storage::capture_store::TemperatureState,
    Option<String>,
);

/// Read the sensor temperature along with how it was obtained.
///
/// A DSLR exposes no sensor thermometer, so a capture from one records
/// `missing` rather than a plausible-looking number. Recording an invented
/// value is worse than recording none: a drift model cannot tell the two apart.
///
/// The reading also feeds the hub's flagged camera-sensor fallback (H6),
/// which is never an ambient source. This is a blocking OLS call under the
/// camera mutex: from async code use [`read_temperature_blocking`].
pub(crate) fn read_temperature(state: &AppState) -> TemperatureRead {
    use crate::storage::capture_store::TemperatureState;
    let celsius = {
        let cam_lock = state.camera.lock().unwrap();
        cam_lock
            .as_ref()
            .and_then(|c| c.get_parameter(OlsCamOptionId::Temperature).ok())
            .map(|p| p.cur_val)
            .filter(|v| v.is_finite())
    };
    publish_sensor_temperature(state, celsius);
    match celsius {
        Some(v) => (
            Some(v),
            TemperatureState::Measured,
            Some("camera_sensor".to_string()),
        ),
        None => (None, TemperatureState::Missing, None),
    }
}

/// [`read_temperature`] on a blocking thread, for async callers (D3).
pub(crate) async fn read_temperature_blocking(state: &AppState) -> TemperatureRead {
    let state = state.clone();
    tokio::task::spawn_blocking(move || read_temperature(&state))
        .await
        .unwrap_or((
            None,
            crate::storage::capture_store::TemperatureState::Missing,
            None,
        ))
}

/// Hand a camera sensor reading (already read; nothing here calls the
/// camera) to the hub's flagged H6 fallback. `None` clears it: a camera
/// with no thermometer, or none connected.
pub(crate) fn publish_sensor_temperature(state: &AppState, celsius: Option<f64>) {
    use crate::equipment::types::{Observed, Source};
    let hub = &state.equipment;
    let observed = match celsius.filter(|v| v.is_finite()) {
        Some(value) => Observed::fresh_at(value, Source::Property, hub.clock().as_ref()),
        None => Observed::not_set(Source::Property),
    };
    let camera = state
        .camera_runtime
        .read()
        .ok()
        .and_then(|runtime| runtime.camera_name.clone());
    hub.set_camera_sensor_temperature(observed, camera.filter(|_| celsius.is_some()));
}

fn disable_auto_exposure(camera: &OlsCamera, options: &[OlsCamOptionId]) -> Result<(), StatusCode> {
    if !options.contains(&OlsCamOptionId::AutoExp) {
        return Ok(());
    }
    let auto = camera
        .get_parameter(OlsCamOptionId::AutoExp)
        .map_err(|error| {
            tracing::error!("Failed to read auto-exposure state: {error}");
            StatusCode::BAD_GATEWAY
        })?;
    if auto.cur_val <= 0.5 {
        return Ok(());
    }
    if auto.read_only {
        tracing::error!("Camera auto exposure is active and read-only");
        return Err(StatusCode::CONFLICT);
    }
    camera
        .set_parameter(OlsCamOptionId::AutoExp, 0.0)
        .map_err(|error| {
            tracing::error!("Failed to disable auto exposure: {error}");
            StatusCode::BAD_GATEWAY
        })?;
    let applied = camera
        .get_parameter(OlsCamOptionId::AutoExp)
        .map_err(|error| {
            tracing::error!("Failed to verify manual exposure mode: {error}");
            StatusCode::BAD_GATEWAY
        })?;
    if applied.cur_val > 0.5 {
        tracing::error!("Camera remained in auto-exposure mode after a manual request");
        return Err(StatusCode::CONFLICT);
    }
    Ok(())
}

/// Apply the sensor pedestal/offset and return the camera's readback. A value
/// supplied in a capture request is never metadata-only: unsupported hardware
/// rejects it so the archive cannot claim a setting the camera did not use.
fn apply_offset(
    camera: &OlsCamera,
    options: &[OlsCamOptionId],
    requested: Option<u32>,
) -> Result<Option<f64>, StatusCode> {
    let Some(requested) = requested else {
        return Ok(None);
    };
    if !options.contains(&OlsCamOptionId::BlackLevel) {
        tracing::warn!(
            "Capture requested offset {requested}, but camera exposes no offset control"
        );
        return Err(StatusCode::UNPROCESSABLE_ENTITY);
    }
    let parameter = camera
        .get_parameter(OlsCamOptionId::BlackLevel)
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let requested = requested as f64;
    if parameter.read_only || requested < parameter.min_val || requested > parameter.max_val {
        return Err(StatusCode::UNPROCESSABLE_ENTITY);
    }
    camera
        .set_parameter(OlsCamOptionId::BlackLevel, requested)
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let applied = camera
        .get_parameter(OlsCamOptionId::BlackLevel)
        .map_err(|_| StatusCode::BAD_GATEWAY)?
        .cur_val;
    Ok(Some(applied))
}

fn stream_frame_bit_depth(format: OlsStreamType) -> Option<i64> {
    match format {
        OlsStreamType::Mjpeg
        | OlsStreamType::Rgb24
        | OlsStreamType::Mono8
        | OlsStreamType::Raw8 => Some(8),
        OlsStreamType::Mono16 | OlsStreamType::Raw16 => Some(16),
        _ => None,
    }
}

/// Push the requested exposure onto whichever control this camera has.
///
/// Returns the exposure the hardware settled on. Errors are surfaced, never
/// swallowed — a capture whose exposure could not be set is not a capture.
fn apply_exposure(
    camera: &crate::hardware::camera::OlsCamera,
    options: &[OlsCamOptionId],
    requested_s: f64,
    warnings: &mut Vec<String>,
) -> Result<Applied, StatusCode> {
    use crate::hardware::dslr_controls::nearest_shutter;

    if options.contains(&OlsCamOptionId::Exp) || options.contains(&OlsCamOptionId::Shutter) {
        disable_auto_exposure(camera, options)?;
    }

    // Continuous exposure control (astronomy cameras): milliseconds.
    if options.contains(&OlsCamOptionId::Exp) {
        camera
            .set_parameter(OlsCamOptionId::Exp, requested_s * 1000.0)
            .map_err(|e| {
                tracing::error!("Failed to set exposure: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
        // Read back: drivers clamp to their own min/max and round to a step.
        let applied_ms = camera
            .get_parameter(OlsCamOptionId::Exp)
            .map(|p| p.cur_val)
            .map_err(|error| {
                tracing::error!("Failed to read back exposure: {error}");
                StatusCode::BAD_GATEWAY
            })?;
        return Ok(Applied {
            value: applied_ms / 1000.0,
            label: None,
        });
    }

    // Enumerated shutter ladder (DSLR / mirrorless).
    if options.contains(&OlsCamOptionId::Shutter) {
        let labels = camera
            .parameter_choices(OlsCamOptionId::Shutter)
            .map_err(|e| {
                tracing::error!("Failed to read shutter choices: {}", e);
                StatusCode::INTERNAL_SERVER_ERROR
            })?;

        match nearest_shutter(&labels, requested_s) {
            Some(choice) => {
                tracing::info!(
                    "Shutter: requested {:.4}s -> choice {} \"{}\" ({:.4}s)",
                    requested_s,
                    choice.index,
                    choice.label,
                    choice.value
                );
                camera
                    .set_parameter(OlsCamOptionId::Shutter, choice.index as f64)
                    .map_err(|e| {
                        tracing::error!("Failed to set shutter to {}: {}", choice.label, e);
                        StatusCode::INTERNAL_SERVER_ERROR
                    })?;
                return Ok(Applied {
                    value: choice.value,
                    label: Some(choice.label),
                });
            }
            None => {
                // Body is in bulb/auto only, or reported no usable labels.
                warnings.push(format!(
                    "Camera exposed no numeric shutter speed (choices: {}); \
                     exposure left as the camera has it",
                    if labels.is_empty() {
                        "none".to_string()
                    } else {
                        labels.join(", ")
                    }
                ));
                return Ok(Applied {
                    value: requested_s,
                    label: None,
                });
            }
        }
    }

    warnings.push(
        "Camera exposes no exposure control; the value on the body was used as-is".to_string(),
    );
    Ok(Applied {
        value: requested_s,
        label: None,
    })
}

/// Push the requested gain onto whichever control this camera has (continuous
/// `Gain`, or an enumerated `Iso` ladder on a DSLR).
fn apply_gain(
    camera: &crate::hardware::camera::OlsCamera,
    options: &[OlsCamOptionId],
    requested: Option<u32>,
    warnings: &mut Vec<String>,
) -> Result<Applied, StatusCode> {
    use crate::hardware::dslr_controls::nearest_iso;

    if options.contains(&OlsCamOptionId::Gain) {
        if let Some(gain) = requested {
            camera
                .set_parameter(OlsCamOptionId::Gain, gain as f64)
                .map_err(|e| {
                    tracing::error!("Failed to set gain: {}", e);
                    StatusCode::INTERNAL_SERVER_ERROR
                })?;
        }
        let applied = camera
            .get_parameter(OlsCamOptionId::Gain)
            .map(|p| p.cur_val)
            .map_err(|error| {
                tracing::error!("Failed to read back gain: {error}");
                StatusCode::BAD_GATEWAY
            })?;
        return Ok(Applied {
            value: applied,
            label: None,
        });
    }

    if options.contains(&OlsCamOptionId::Iso) {
        let labels = camera.parameter_choices(OlsCamOptionId::Iso).map_err(|e| {
            tracing::error!("Failed to read ISO choices: {}", e);
            StatusCode::INTERNAL_SERVER_ERROR
        })?;

        // No gain requested: report what the body is already set to rather
        // than changing it. Manual control stays the operator's.
        let current_index = camera
            .get_parameter(OlsCamOptionId::Iso)
            .map(|p| p.cur_val as usize)
            .unwrap_or(usize::MAX);

        let Some(gain) = requested else {
            let (value, label) = labels
                .get(current_index)
                .map(|l| {
                    (
                        crate::hardware::dslr_controls::parse_iso(l).unwrap_or(0.0),
                        Some(l.clone()),
                    )
                })
                .unwrap_or((0.0, None));
            return Ok(Applied { value, label });
        };

        match nearest_iso(&labels, gain as f64) {
            Some(choice) => {
                tracing::info!(
                    "ISO: requested {} -> choice {} \"{}\" ({})",
                    gain,
                    choice.index,
                    choice.label,
                    choice.value
                );
                camera
                    .set_parameter(OlsCamOptionId::Iso, choice.index as f64)
                    .map_err(|e| {
                        tracing::error!("Failed to set ISO to {}: {}", choice.label, e);
                        StatusCode::INTERNAL_SERVER_ERROR
                    })?;
                return Ok(Applied {
                    value: choice.value,
                    label: Some(choice.label),
                });
            }
            None => {
                warnings.push("Camera exposed no numeric ISO setting; gain ignored".to_string());
                return Ok(Applied {
                    value: 0.0,
                    label: None,
                });
            }
        }
    }

    if requested.is_some() {
        warnings.push("Camera exposes no gain or ISO control; gain ignored".to_string());
    }
    Ok(Applied {
        value: 0.0,
        label: None,
    })
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbortExposure {
    capture_id: Option<String>,
}

pub fn abort_exposure_value(
    state: &AppState,
    request: AbortExposure,
) -> Result<serde_json::Value, ApiError> {
    // The capture owns the acquisition and camera locks; never wait on either.
    let runtime = state.camera_runtime.read().unwrap();
    if runtime.activity != CameraActivity::Exposing
        || (request.capture_id.is_some() && request.capture_id != runtime.operation_id)
    {
        return Ok(serde_json::json!({"status":"not_exposing"}));
    }
    if runtime.bulb.request() {
        return Ok(serde_json::json!({"status":"aborting","capture_id":runtime.operation_id}));
    }
    if runtime.bulb.closed() {
        return Ok(serde_json::json!({"status":"not_exposing"}));
    }
    Err(ApiError::new(
        StatusCode::CONFLICT,
        "exposure_abort_unsupported",
        "Only an open bulb exposure can be cut short. A timed shutter must finish.",
    ))
}

pub async fn abort_exposure(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Result<Json<serde_json::Value>, ApiError> {
    // Never silently discard a supplied target when Content-Type is missing.
    let request = if body.is_empty() {
        AbortExposure::default()
    } else {
        serde_json::from_slice(&body).map_err(|e| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_exposure_abort",
                e.to_string(),
            )
        })?
    };
    abort_exposure_value(&state, request).map(Json)
}

/// Stop the preview stream. This is separate from bulb release.
pub(crate) async fn stop_stream_control(state: &AppState) -> Result<serde_json::Value, ApiError> {
    // A controls refresh can briefly own the camera just as the operator
    // returns to the Camera tab. Wait only for a currently streaming camera
    // and never carry a pending stop across a stream restart or reconnect.
    let generation = state.current_camera_generation();
    let busy = || {
        let activity = state.camera_runtime.read().unwrap().activity;
        if activity == CameraActivity::Exposing {
            ApiError::new(
                StatusCode::CONFLICT,
                "exposure_abort_unsupported",
                "Live view cannot be stopped during an exposure; wait for the capture to finish",
            )
        } else {
            ApiError::new(
                StatusCode::CONFLICT,
                "camera_busy",
                "Camera control is busy with another operation",
            )
        }
    };
    let _acquisition = match state.acquisition.try_lock() {
        Ok(guard) => guard,
        Err(_) => {
            if state.camera_runtime.read().unwrap().activity != CameraActivity::Streaming {
                return Err(busy());
            }
            let guard = tokio::time::timeout(
                std::time::Duration::from_millis(500),
                state.acquisition.lock(),
            )
            .await
            .map_err(|_| busy())?;
            if generation != state.current_camera_generation()
                || state.camera_runtime.read().unwrap().activity != CameraActivity::Streaming
            {
                return Err(busy());
            }
            guard
        }
    };
    let was_streaming = *state.streaming.lock().unwrap();

    let stop_error = {
        let mut cam_lock = state.camera.lock().unwrap();
        let camera = cam_lock.as_mut().ok_or_else(ApiError::no_camera)?;
        if was_streaming {
            camera.stop_stream().err().map(|e| e.to_string())
        } else {
            None
        }
    };

    *state.streaming.lock().unwrap() = false;
    state.clear_camera_observations();
    {
        let mut runtime = state.camera_runtime.write().unwrap();
        runtime.activity = if stop_error.is_some() {
            CameraActivity::Error
        } else {
            CameraActivity::Idle
        };
        runtime.streaming = false;
        runtime.active_format_index = None;
        runtime.operation_id = None;
        runtime.exposure_started_at = None;
        runtime.exposure_duration_s = None;
        runtime.last_error = stop_error.clone();
    }

    if let Some(error) = stop_error {
        return Err(ApiError::hardware(format!(
            "Camera stream stopped with a driver error: {error}"
        )));
    }

    Ok(serde_json::json!({
        "status": "stopped",
        "was_streaming": was_streaming,
        "exposure_aborted": false,
    }))
}

pub async fn abort(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    tracing::info!("Camera stream stop requested");
    match stop_stream_control(&state).await {
        Ok(value) => Ok(Json(value)),
        // The original `/camera/abort` route was idempotent. Keep that
        // compatibility while `/camera/stream/stop` remains the strict API.
        Err(error) if error.code == "camera_not_connected" => Ok(Json(serde_json::json!({
            "status": "stopped",
            "was_streaming": false,
            "exposure_aborted": false,
        }))),
        Err(error) => Err(error),
    }
}

pub async fn stop_stream(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, ApiError> {
    stop_stream_control(&state).await.map(Json)
}

/// POST /camera/snapshot — return the latest preview frame as a JPEG payload
/// for the Django relay/browser path.
pub async fn snapshot(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    preview_snapshot_value(&state).map(Json)
}

/// One lifecycle/freshness contract for direct HTTP and relayed snapshots.
/// Encoding happens outside publication locks, followed by a second check so
/// disconnect/reconnect during JPEG work cannot publish retired pixels.
pub(crate) fn preview_snapshot_value(state: &AppState) -> Result<serde_json::Value, StatusCode> {
    let (connection_id, frame) = {
        let _barrier = state.camera_observation_barrier.lock().unwrap();
        let runtime = state.camera_runtime.read().unwrap().clone();
        let connection_id = runtime
            .connection_id
            .ok_or(StatusCode::PRECONDITION_FAILED)?;
        if !runtime.streaming {
            return Err(StatusCode::PRECONDITION_FAILED);
        }
        let frame = state
            .latest_frame
            .lock()
            .unwrap()
            .clone()
            .ok_or(StatusCode::NOT_FOUND)?;
        if !preview_context_matches(state, &connection_id, &frame) {
            return Err(StatusCode::NOT_FOUND);
        }
        (connection_id, frame)
    };
    let jpeg = encode_frame_jpeg(&frame).ok_or(StatusCode::UNSUPPORTED_MEDIA_TYPE)?;
    let data_base64 = base64::engine::general_purpose::STANDARD.encode(jpeg);
    let _barrier = state.camera_observation_barrier.lock().unwrap();
    if !preview_context_matches(state, &connection_id, &frame) {
        return Err(StatusCode::CONFLICT);
    }
    Ok(serde_json::json!({
        "status": "ok",
        "format": "JPEG",
        "mime_type": "image/jpeg",
        "connection_id": connection_id,
        "stream_generation": frame.stream_generation,
        "width": frame.width,
        "height": frame.height,
        "frame_counter": frame.frame_counter,
        "timestamp": frame.unix_timestamp,
        "data_base64": data_base64,
    }))
}

// Caller holds camera_observation_barrier. The frame need not still be latest
// at return: a newer frame from the same generation does not retire this one.
fn preview_context_matches(state: &AppState, connection_id: &str, frame: &FrameData) -> bool {
    let runtime = state.camera_runtime.read().unwrap().clone();
    let registered = state
        .devices
        .read()
        .unwrap()
        .connection_id(crate::hardware::health::DeviceKind::Camera);
    let now = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    let age = now - frame.unix_timestamp;
    runtime.connection_id.as_deref() == Some(connection_id)
        && registered.as_deref() == Some(connection_id)
        && runtime.streaming
        && frame.stream_generation == state.current_camera_generation()
        && frame.width > 0
        && frame.height > 0
        && frame.unix_timestamp.is_finite()
        && (-1.0..=5.0).contains(&age)
}

/// MJPEG Stream placeholder
pub async fn stream_mjpeg() -> Result<String, StatusCode> {
    tracing::info!("MJPEG stream requested");
    Ok("Use /api/v1/camera/stream/start to start WebSocket stream".to_string())
}

// ───────────────────────── Manual parameter control ─────────────────────────
// The daemon exposes the camera's *entire* control surface so the UI can offer
// traditional, NINA/SharpCap-style manual control of every supported option.
// AI/autonomy is layered on top of these same primitives — it never replaces
// the operator's ability to drive each parameter directly.

#[derive(Debug, Serialize)]
pub struct CamParamInfo {
    /// Stable snake_case key (e.g. "exposure", "gain", "cooler_target").
    pub name: String,
    /// Driver-independent human label suitable for a generated control panel.
    pub label: String,
    /// acquisition | cooling | image | advanced
    pub group: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<&'static str>,
    /// Value semantics: bool, number, msec, percent, kelvin, celsius, selection.
    pub kind: String,
    pub read_only: bool,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub default: f64,
    pub current: f64,
    /// For `kind == "selection"`, the camera's own labels in index order, so
    /// `choices[current as usize]` is what the body is set to. Empty for
    /// continuous controls.
    ///
    /// Without these the UI can only render a bare integer slider for `iso`
    /// and `shutter` — the operator would be choosing "17" with no way to know
    /// it means 1/125 s. Manual control is only real if the labels are visible.
    pub choices: Vec<String>,
    /// Parsed physical value of the current choice: seconds for `shutter`,
    /// ISO for `iso`. `None` for non-numeric labels ("bulb", "Auto").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_value: Option<f64>,
}

fn parameter_group(id: OlsCamOptionId) -> &'static str {
    use OlsCamOptionId::*;
    match id {
        AutoExp | Exp | Gain | Iso | Shutter | BlackLevel | AverageBin => "acquisition",
        Temperature | CoolerTarget | CoolerOn | FanOn | CoolerPowerPerc => "cooling",
        AutoWb | Wb | WbR | WbB | Gamma | Brightness | Contrast | LiveStretch => "image",
        _ => "advanced",
    }
}

fn parameter_unit(id: OlsCamOptionId, option_type: OlsCamOptionType) -> Option<&'static str> {
    match option_type {
        OlsCamOptionType::Msec => return Some("ms"),
        OlsCamOptionType::Percent => return Some("percent"),
        OlsCamOptionType::Kelvin => return Some("K"),
        OlsCamOptionType::Celsius => return Some("degC"),
        _ => {}
    }

    use OlsCamOptionId::*;
    match id {
        Exp => Some("ms"),
        CaptureDelay => Some("s"),
        Temperature | CoolerTarget => Some("degC"),
        CoolerPowerPerc => Some("percent"),
        Gain | BlackLevel | Brightness | Contrast | Gamma | Wb | WbR | WbB => Some("driver_units"),
        Iso => Some("ISO"),
        _ => None,
    }
}

pub(crate) fn parameter_info(camera: &OlsCamera, id: OlsCamOptionId, p: CamParam) -> CamParamInfo {
    let choices = if p.option_type == OlsCamOptionType::Selection {
        camera.parameter_choices(id).unwrap_or_else(|e| {
            tracing::warn!("Could not read choices for {:?}: {}", id, e);
            Vec::new()
        })
    } else {
        Vec::new()
    };
    let current_label = choices.get(p.cur_val as usize);
    let current_value = current_label.and_then(|label| match id {
        OlsCamOptionId::Shutter => crate::hardware::dslr_controls::parse_shutter_seconds(label),
        OlsCamOptionId::Iso => crate::hardware::dslr_controls::parse_iso(label),
        _ => None,
    });

    CamParamInfo {
        name: option_name(id).to_string(),
        label: option_label(id).to_string(),
        group: parameter_group(id),
        unit: parameter_unit(id, p.option_type),
        kind: option_type_name(p.option_type).to_string(),
        // Preview start/stop owns the viewfinder flag. Exposing a competing
        // raw toggle lets the camera and preview worker immediately undo it.
        read_only: p.read_only
            || matches!(id, OlsCamOptionId::KeepImages | OlsCamOptionId::Viewfinder),
        min: p.min_val,
        max: p.max_val,
        step: p.step_size,
        default: p.def_val,
        current: p.cur_val,
        choices,
        current_value,
    }
}

fn read_parameters(camera: &OlsCamera) -> Result<Vec<CamParamInfo>, ApiError> {
    let options = camera
        .supported_options()
        .map_err(|e| ApiError::hardware(format!("Could not list camera controls: {e}")))?;
    options
        .into_iter()
        .map(|id| {
            camera
                .get_parameter(id)
                .map(|parameter| parameter_info(camera, id, parameter))
                .map_err(|error| {
                    ApiError::hardware(format!(
                        "Could not read camera control '{}': {error}",
                        option_name(id)
                    ))
                })
        })
        .collect()
}

fn update_runtime_telemetry(state: &AppState, controls: &[CamParamInfo]) {
    let temperature = {
        let mut runtime = state.camera_runtime.write().unwrap();
        runtime.temperature_c = controls
            .iter()
            .find(|control| control.name == "temperature")
            .map(|control| control.current);
        runtime.cooler_on = controls
            .iter()
            .find(|control| control.name == "cooler_on")
            .map(|control| control.current > 0.5);
        runtime.temperature_c
    };
    // The reading just made also feeds the hub's flagged H6 fallback.
    publish_sensor_temperature(state, temperature);
}

/// GET /camera/parameters — introspect every supported option with its
/// min/max/step/current so the UI can render adaptive manual controls.
pub async fn get_parameters(
    State(state): State<AppState>,
) -> Result<Json<Vec<CamParamInfo>>, ApiError> {
    let acquisition = state.acquisition.clone().try_lock_owned().map_err(|_| {
        ApiError::new(
            StatusCode::CONFLICT,
            "camera_busy",
            "Camera controls cannot be refreshed during another camera operation",
        )
    })?;
    let worker_state = state.clone();
    let controls = tokio::task::spawn_blocking(move || {
        let _acquisition = acquisition;
        let cam_lock = worker_state.camera.lock().unwrap();
        let camera = cam_lock.as_ref().ok_or_else(ApiError::no_camera)?;
        let controls = read_parameters(camera)?;
        drop(cam_lock);
        update_runtime_telemetry(&worker_state, &controls);
        Ok::<_, ApiError>(controls)
    })
    .await
    .map_err(|error| ApiError::hardware(format!("Camera control read failed: {error}")))??;
    Ok(Json(controls))
}

#[derive(Debug, Deserialize)]
pub struct SetParamRequest {
    pub name: String,
    pub value: f64,
}

/// POST /camera/parameters — set a single option by name
/// (exposure, gain, gamma, cooler_target, cooler_on, fan_on, ...).
pub async fn set_parameter(
    State(state): State<AppState>,
    Json(req): Json<SetParamRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // A hardware write and its readback may wait for the current USB preview
    // transfer. Keep that work off the async workers that deliver live frames.
    // Moving ownership into the worker also protects a write if HTTP is cancelled.
    let acquisition = state.acquisition.clone().lock_owned().await;
    tokio::task::spawn_blocking(move || {
        let _acquisition = acquisition;
        apply_parameter(&state, &req)
    })
    .await
    .map_err(|error| ApiError::hardware(format!("Camera control write failed: {error}")))?
    .map(Json)
}

fn apply_parameter(state: &AppState, req: &SetParamRequest) -> Result<serde_json::Value, ApiError> {
    let id = parse_option(&req.name).ok_or_else(|| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "unknown_camera_control",
            format!("Unknown camera control '{}'", req.name),
        )
    })?;

    let cam_lock = state.camera.lock().unwrap();
    let camera = cam_lock.as_ref().ok_or_else(ApiError::no_camera)?;

    let parameter = camera.get_parameter(id).map_err(|_| {
        ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unsupported_camera_control",
            format!("The connected camera does not expose '{}'", req.name),
        )
    })?;
    if id == OlsCamOptionId::Viewfinder {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "camera_control_managed",
            "The camera viewfinder is managed by preview Start/Stop; use those controls instead",
        ));
    }
    if parameter.read_only || id == OlsCamOptionId::KeepImages {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "camera_control_read_only",
            format!("Camera control '{}' is read-only", req.name),
        ));
    }
    if !req.value.is_finite() || req.value < parameter.min_val || req.value > parameter.max_val {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "camera_control_out_of_range",
            format!(
                "Value {} is outside the supported range {}..={} for '{}'",
                req.value, parameter.min_val, parameter.max_val, req.name
            ),
        ));
    }
    if parameter.option_type == OlsCamOptionType::Bool && !matches!(req.value, 0.0 | 1.0) {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_camera_control_value",
            format!("Boolean camera control '{}' accepts only 0 or 1", req.name),
        ));
    }
    if parameter.option_type == OlsCamOptionType::Selection && req.value.fract() != 0.0 {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_camera_control_value",
            format!(
                "Selection camera control '{}' requires an integer choice index",
                req.name
            ),
        ));
    }

    camera
        .set_parameter(id, req.value)
        .map_err(|e| ApiError::hardware(format!("Could not set '{}': {e}", req.name)))?;

    let current = camera
        .get_parameter(id)
        .map(|p| p.cur_val)
        .map_err(|e| ApiError::hardware(format!("Could not read back '{}': {e}", req.name)))?;

    if matches!(
        parameter.option_type,
        OlsCamOptionType::Selection | OlsCamOptionType::Bool
    ) && current != req.value
    {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "camera_control_not_applied",
            format!(
                "Camera did not apply '{}' choice {} (read back {}). Check the camera's shooting mode and control locks.",
                req.name, req.value, current
            ),
        ));
    }

    if id == OlsCamOptionId::Temperature {
        state.camera_runtime.write().unwrap().temperature_c = Some(current);
    } else if id == OlsCamOptionId::CoolerOn {
        state.camera_runtime.write().unwrap().cooler_on = Some(current > 0.5);
    }
    // A control that changes the recorded signal voids frame baselines (H2).
    if let Some((key, value)) = exposure_setting(id, current) {
        let runtime = state.camera_runtime.read().unwrap().clone();
        equipment::settings_applied(
            &state.equipment,
            &runtime,
            BTreeMap::from([(key, value)]),
            "parameter",
            None,
        );
    }

    Ok(serde_json::json!({
        "status": "ok",
        "name": req.name,
        "requested_value": req.value,
        "value": current,
        "applied_value": current,
    }))
}

#[derive(Debug, Serialize)]
pub struct FormatInfo {
    pub index: usize,
    /// Stable for this camera connection; clients should send this index back
    /// unchanged rather than rebuilding a format from width/height alone.
    pub id: String,
    pub format: String,
    pub width: i32,
    pub height: i32,
    pub bin: i32,
    pub roi_num: i32,
    pub roi_den: i32,
    pub framerate: f32,
    pub previewable: bool,
    /// Whether the daemon can persist this format as a capture. This does not
    /// claim the encoding is linear, lossless, or suitable for calibration.
    pub capture_supported: bool,
    /// Acquisition mode: `"liveview"` costs no shutter actuations and is the
    /// right choice for framing and focusing; `"still"` fires the shutter once
    /// per frame and is the right choice for science frames. On a DSLR the
    /// driver lists liveview first, so index 0 is always the free one.
    pub mode: &'static str,
}

fn stream_type_previewable(format: OlsStreamType) -> bool {
    matches!(
        format,
        OlsStreamType::Mjpeg
            | OlsStreamType::Rgb24
            | OlsStreamType::Mono8
            | OlsStreamType::Mono16
            | OlsStreamType::Raw8
    )
}

fn stream_type_capture_supported(format: OlsStreamType) -> bool {
    matches!(
        format,
        OlsStreamType::Mjpeg
            | OlsStreamType::Rgb24
            | OlsStreamType::Mono8
            | OlsStreamType::Raw8
            | OlsStreamType::Mono16
            | OlsStreamType::Raw16
    )
}

pub(crate) fn format_info(index: usize, f: &StreamFormat) -> FormatInfo {
    FormatInfo {
        index,
        id: format!("format-{index}"),
        format: format!("{:?}", f.format),
        width: f.width,
        height: f.height,
        bin: f.bin,
        roi_num: f.roi_num,
        roi_den: f.roi_den,
        framerate: f.framerate,
        previewable: stream_type_previewable(f.format),
        capture_supported: stream_type_capture_supported(f.format),
        mode: if f.is_liveview() { "liveview" } else { "still" },
    }
}

/// GET /camera/formats — list selectable stream formats / binning modes.
pub async fn get_formats(State(state): State<AppState>) -> Result<Json<Vec<FormatInfo>>, ApiError> {
    let _acquisition = state.acquisition.try_lock().map_err(|_| {
        ApiError::new(
            StatusCode::CONFLICT,
            "camera_busy",
            "Camera formats cannot be refreshed during another camera operation",
        )
    })?;
    let cam_lock = state.camera.lock().unwrap();
    let camera = cam_lock.as_ref().ok_or_else(ApiError::no_camera)?;

    let formats = camera.formats().map_err(|e| {
        tracing::error!("Failed to get formats: {}", e);
        ApiError::hardware(format!("Could not read camera formats: {e}"))
    })?;

    let list = formats
        .iter()
        .enumerate()
        .map(|(i, f)| format_info(i, f))
        .collect();
    Ok(Json(list))
}

#[derive(Debug, Serialize)]
pub struct CameraCapabilityInfo {
    pub supports_stream: bool,
    pub supports_dedicated_still: bool,
    pub supports_exposure_abort: bool,
    pub supports_cooling: bool,
    pub supports_temperature: bool,
    pub supports_hardware_binning: bool,
    pub supports_roi: bool,
}

#[derive(Debug, Serialize)]
pub struct CameraFrameInfo {
    pub stream_generation: u64,
    pub counter: i32,
    pub timestamp: f64,
    pub width: i32,
    pub height: i32,
    pub format: String,
}

#[derive(Debug, Serialize)]
pub struct CameraDescriptor {
    pub connected: bool,
    /// Unique for this connection. Reconnect produces a new id.
    pub connection_id: Option<String>,
    pub name: Option<String>,
    pub driver_id: Option<String>,
    /// Driver-local, scan-scoped selector. It is not a permanent hardware id.
    pub device_index: Option<i32>,
    /// Null until the native bridge exposes a vendor serial/VID/PID identity.
    pub hardware_id: Option<String>,
    pub activity: CameraActivity,
    pub streaming: bool,
    pub active_format_index: Option<usize>,
    pub operation_id: Option<String>,
    pub exposure_progress: Option<f64>,
    pub temperature_c: Option<f64>,
    pub cooler_on: Option<bool>,
    pub last_error: Option<String>,
    pub capabilities: CameraCapabilityInfo,
    pub formats: Vec<FormatInfo>,
    pub controls: Vec<CamParamInfo>,
    pub latest_frame: Option<CameraFrameInfo>,
}

/// GET /camera — one frontend-ready description of the connected camera.
///
/// A generated Equipment screen should not need to race separate status,
/// parameter and format requests just to decide which controls to render.
pub async fn get_camera_descriptor(
    State(state): State<AppState>,
) -> Result<Json<CameraDescriptor>, ApiError> {
    // Reading every control calls into the vendor SDK. Do not mix camera A's
    // identity with camera B's controls during reconnect, or compete with a
    // long exposure. `/status` remains the non-blocking endpoint to poll while
    // this returns `camera_busy`.
    let _acquisition = state.acquisition.try_lock().map_err(|_| {
        ApiError::new(
            StatusCode::CONFLICT,
            "camera_busy",
            "Camera descriptor cannot be refreshed during another camera operation",
        )
    })?;
    let connection_before = state.camera_runtime.read().unwrap().connection_id.clone();

    let (formats, controls, supports_still, supports_exposure_abort) = {
        let cam_lock = state.camera.lock().unwrap();
        match cam_lock.as_ref() {
            Some(camera) => {
                let formats = camera.formats().map_err(|e| {
                    ApiError::hardware(format!("Could not read camera formats: {e}"))
                })?;
                let controls = read_parameters(camera)?;
                (
                    formats,
                    controls,
                    camera.supports_still_capture(),
                    camera.supports_bulb(),
                )
            }
            None => (Vec::new(), Vec::new(), false, false),
        }
    };
    update_runtime_telemetry(&state, &controls);

    let runtime = state.camera_runtime.read().unwrap().clone();
    if runtime.connection_id != connection_before {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "camera_changed_during_read",
            "Camera changed while its descriptor was being read; refresh it again",
        ));
    }
    let latest = state.latest_frame.lock().unwrap().clone();

    let control_present = |name: &str| controls.iter().any(|control| control.name == name);
    let supports_roi = formats
        .iter()
        .any(|format| format.roi_num != 1 || format.roi_den != 1);
    let supports_hardware_binning = formats.iter().any(|format| format.bin > 1);

    Ok(Json(CameraDescriptor {
        connected: runtime.connection_id.is_some(),
        connection_id: runtime.connection_id.clone(),
        name: runtime.camera_name.clone(),
        driver_id: runtime.driver_id.clone(),
        device_index: runtime.device_index,
        hardware_id: None,
        activity: runtime.activity,
        streaming: runtime.streaming,
        active_format_index: runtime.active_format_index,
        operation_id: runtime.operation_id.clone(),
        exposure_progress: runtime.exposure_progress(chrono::Utc::now()),
        temperature_c: runtime.temperature_c,
        cooler_on: runtime.cooler_on,
        last_error: runtime.last_error.clone(),
        capabilities: CameraCapabilityInfo {
            supports_stream: !formats.is_empty(),
            supports_dedicated_still: supports_still,
            supports_exposure_abort,
            supports_cooling: control_present("cooler_on") || control_present("cooler_target"),
            supports_temperature: control_present("temperature"),
            supports_hardware_binning,
            supports_roi,
        },
        formats: formats
            .iter()
            .enumerate()
            .map(|(index, format)| format_info(index, format))
            .collect(),
        controls,
        latest_frame: latest.map(|frame| CameraFrameInfo {
            stream_generation: frame.stream_generation,
            counter: frame.frame_counter,
            timestamp: frame.unix_timestamp,
            width: frame.width,
            height: frame.height,
            format: format!("{:?}", frame.format),
        }),
    }))
}

/// Fixed display transfer, linear near black and logarithmic in the highlights.
/// Dropping the low byte would erase an entire sky field below 256 ADU.
/// The knee (16 counts) is a display choice, independent of calibration.
fn mono16_display(value: u16) -> u8 {
    static LUT: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let scale = 255.0 / (u16::MAX as f64 / 16.0).asinh();
        (0..=u16::MAX)
            .map(|v| ((v as f64 / 16.0).asinh() * scale).round() as u8)
            .collect()
    })[usize::from(value)]
}

/// Encode a raw camera frame to JPEG bytes for the live-view stream.
/// MJPEG passes through untouched. RGB24 and monochrome inputs become 8-bit previews.
/// Returns `None` for formats we don't preview-encode yet (e.g. 16-bit raw).
pub fn encode_frame_jpeg(f: &FrameData) -> Option<Vec<u8>> {
    if f.format == OlsStreamType::Mjpeg {
        return Some(f.data.clone());
    }
    let (w, h) = (f.width as u32, f.height as u32);
    let dynimg = match f.format {
        OlsStreamType::Rgb24 => {
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, f.data.clone())?)
        }
        OlsStreamType::Mono8 | OlsStreamType::Raw8 => {
            image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, f.data.clone())?)
        }
        OlsStreamType::Mono16 => {
            // OLS stream frames are packed native-endian u16. Convert only the
            // browser copy, with fixed scale so frame brightness is comparable.
            let pixels = usize::try_from(f.width)
                .ok()?
                .checked_mul(usize::try_from(f.height).ok()?)?;
            if pixels == 0 || f.data.len() != pixels.checked_mul(2)? {
                return None;
            }
            let luma = f
                .data
                .chunks_exact(2)
                .map(|p| mono16_display(u16::from_ne_bytes([p[0], p[1]])))
                .collect();
            image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, luma)?)
        }
        _ => return None,
    };
    let mut out = Vec::new();
    dynimg
        .write_to(
            &mut std::io::Cursor::new(&mut out),
            image::ImageOutputFormat::Jpeg(80),
        )
        .ok()?;
    Some(out)
}

/// snake_case key for each option id (stable contract with the UI).
pub(crate) fn option_name(id: OlsCamOptionId) -> &'static str {
    use OlsCamOptionId::*;
    match id {
        AutoExp => "auto_exposure",
        AutoWb => "auto_wb",
        AutoFocus => "auto_focus",
        Exp => "exposure",
        Wb => "white_balance",
        WbR => "wb_red",
        WbB => "wb_blue",
        Focus => "focus",
        Gain => "gain",
        Gamma => "gamma",
        Brightness => "brightness",
        Contrast => "contrast",
        Temperature => "temperature",
        CoolerTarget => "cooler_target",
        CoolerOn => "cooler_on",
        FanOn => "fan_on",
        CoolerPowerPerc => "cooler_power",
        AverageBin => "average_bin",
        BlackLevel => "black_level",
        ConvGainHcg => "conv_gain_hcg",
        ConvGainHdr => "conv_gain_hdr",
        LowNoise => "low_noise",
        HighFullwell => "high_fullwell",
        Iso => "iso",
        Shutter => "shutter",
        Viewfinder => "viewfinder",
        CaptureTarget => "capture_target",
        KeepImages => "keep_images",
        CaptureDelay => "capture_delay",
        Zoom => "zoom",
        LiveStretch => "live_stretch",
    }
}

pub(crate) fn option_label(id: OlsCamOptionId) -> &'static str {
    use OlsCamOptionId::*;
    match id {
        AutoExp => "Auto exposure",
        AutoWb => "Auto white balance",
        AutoFocus => "Camera autofocus",
        Exp => "Exposure",
        Wb => "White balance",
        WbR => "White balance red",
        WbB => "White balance blue",
        Focus => "Camera focus",
        Gain => "Gain",
        Gamma => "Gamma",
        Brightness => "Brightness",
        Contrast => "Contrast",
        Temperature => "Sensor temperature",
        CoolerTarget => "Cooler target",
        CoolerOn => "Cooler",
        FanOn => "Fan",
        CoolerPowerPerc => "Cooler power",
        AverageBin => "Average binning",
        BlackLevel => "Black level / offset",
        ConvGainHcg => "High conversion gain",
        ConvGainHdr => "Conversion gain mode",
        LowNoise => "Low noise mode",
        HighFullwell => "High full-well mode",
        Iso => "ISO",
        Shutter => "Shutter speed",
        Viewfinder => "Camera viewfinder (use preview Start/Stop)",
        CaptureTarget => "Capture target",
        KeepImages => "Keep images on camera",
        CaptureDelay => "Inter-shot delay",
        Zoom => "Live-view zoom",
        LiveStretch => "Automatic preview stretch",
    }
}

pub(crate) fn parse_option(name: &str) -> Option<OlsCamOptionId> {
    use OlsCamOptionId::*;
    Some(match name {
        "auto_exposure" => AutoExp,
        "auto_wb" => AutoWb,
        "auto_focus" => AutoFocus,
        "exposure" => Exp,
        "white_balance" => Wb,
        "wb_red" => WbR,
        "wb_blue" => WbB,
        "focus" => Focus,
        "gain" => Gain,
        "gamma" => Gamma,
        "brightness" => Brightness,
        "contrast" => Contrast,
        "temperature" => Temperature,
        "cooler_target" => CoolerTarget,
        "cooler_on" => CoolerOn,
        "fan_on" => FanOn,
        "cooler_power" => CoolerPowerPerc,
        "average_bin" => AverageBin,
        "black_level" => BlackLevel,
        "conv_gain_hcg" => ConvGainHcg,
        "conv_gain_hdr" => ConvGainHdr,
        "low_noise" => LowNoise,
        "high_fullwell" => HighFullwell,
        "iso" => Iso,
        "shutter" => Shutter,
        "viewfinder" => Viewfinder,
        "capture_target" | "capturetarget" => CaptureTarget,
        "keep_images" => KeepImages,
        "capture_delay" => CaptureDelay,
        "zoom" => Zoom,
        "live_stretch" => LiveStretch,
        _ => return None,
    })
}

pub(crate) fn option_type_name(t: OlsCamOptionType) -> &'static str {
    use OlsCamOptionType::*;
    match t {
        Bool => "bool",
        Number => "number",
        Msec => "msec",
        Percent => "percent",
        Kelvin => "kelvin",
        Celsius => "celsius",
        Selection => "selection",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn native_capture_error_requires_reconnect_without_inventing_idle_state() {
        let mut runtime = crate::state::CameraRuntimeState::default();
        runtime.connection_id = Some("camera-connection".into());
        runtime.activity = CameraActivity::Exposing;
        runtime.operation_id = Some("capture-uncertain".into());
        let detail = mark_capture_outcome_uncertain(
            &mut runtime,
            "capture-uncertain",
            "PTP trigger response was lost",
        );
        assert_eq!(runtime.activity, CameraActivity::Error);
        assert_eq!(runtime.operation_id.as_deref(), Some("capture-uncertain"));
        assert_eq!(runtime.last_error.as_deref(), Some(detail.as_str()));
        assert!(detail.contains("capture-uncertain"));
        assert!(detail.contains("PTP trigger response was lost"));
        assert!(detail.contains("reconnect"));
    }

    #[tokio::test]
    async fn acquisition_panic_marks_uncertain_before_releasing_ownership() {
        let acquisition = std::sync::Arc::new(tokio::sync::Mutex::new(()));
        let mut state = crate::state::CameraRuntimeState::default();
        state.connection_id = Some("camera-connection".into());
        state.activity = CameraActivity::Exposing;
        state.operation_id = Some("panicked-capture".into());
        let runtime = std::sync::Arc::new(std::sync::RwLock::new(state));
        let task_acquisition = acquisition.clone();
        let task_runtime = runtime.clone();
        let result = tokio::spawn(async move {
            let _ownership = task_acquisition.lock().await;
            let _panic_guard = CapturePanicGuard(&task_runtime);
            panic!("injected acquisition failure");
        })
        .await;
        assert!(result.unwrap_err().is_panic());
        let _next_ownership = acquisition.lock().await;
        let state = runtime.read().unwrap();
        assert_eq!(state.activity, CameraActivity::Error);
        assert!(state
            .last_error
            .as_deref()
            .unwrap()
            .contains("panicked-capture"));
    }

    #[test]
    fn legacy_capture_requests_retain_camera_originals() {
        for legacy in [
            serde_json::json!({}),
            serde_json::json!({"keep_images": true}),
            serde_json::json!({"keep_images": false}),
        ] {
            let mut request = legacy;
            request["exposure"] = serde_json::json!(1.0);
            let params: CaptureParams = serde_json::from_value(request).unwrap();
            assert_eq!(params.retention_policy, RetentionPolicy::RetainOnCamera);
            assert!(validate_retention_policy(params.retention_policy).is_ok());
        }
    }

    #[test]
    fn acknowledgement_cannot_enable_unqualified_deletion() {
        let params: CaptureParams = serde_json::from_value(serde_json::json!({
            "exposure": 1.0,
            "retention_policy": "delete_after_verified_local_commit",
            "retention_acknowledgement": {"policy": "delete_after_verified_local_commit", "policy_version": 1}
        })).unwrap();
        assert!(params.retention_acknowledgement.is_some());
        assert!(validate_retention_policy(params.retention_policy).is_err());
    }

    #[test]
    fn unknown_retention_policy_is_not_silently_accepted() {
        assert!(serde_json::from_value::<CaptureParams>(serde_json::json!({
            "exposure": 1.0, "retention_policy": "delete_now"
        }))
        .is_err());
    }

    fn stream_format(
        format: OlsStreamType,
        width: i32,
        height: i32,
        bin: i32,
        framerate: f32,
    ) -> StreamFormat {
        StreamFormat {
            format,
            width,
            height,
            bin,
            roi_num: 1,
            roi_den: 1,
            framerate,
        }
    }

    #[test]
    fn phase1_camera_select_format_defaults_to_previewable_and_accepts_exact_index() {
        let formats = [
            stream_format(OlsStreamType::Yuv2, 1920, 1080, 1, 5.0),
            stream_format(OlsStreamType::Mjpeg, 1920, 1080, 1, 30.0),
            stream_format(OlsStreamType::Mono16, 1280, 960, 2, 0.0),
        ];

        let (default_index, default_format) = select_format(&formats, None).unwrap();
        assert_eq!(default_index, 1);
        assert_eq!(default_format.format, OlsStreamType::Mjpeg);
        assert_eq!((default_format.width, default_format.height), (1920, 1080));

        let (selected_index, selected_format) = select_format(&formats, Some(2)).unwrap();
        assert_eq!(selected_index, 2);
        assert_eq!(selected_format.format, OlsStreamType::Mono16);
        assert_eq!(selected_format.bin, 2);
    }

    #[test]
    fn phase1_camera_select_format_rejects_empty_and_out_of_range_requests() {
        let empty = select_format(&[], None).unwrap_err();
        assert_eq!(empty.status, StatusCode::BAD_GATEWAY);
        assert_eq!(empty.code, "camera_has_no_formats");

        let formats = [stream_format(OlsStreamType::Mono8, 640, 480, 1, 15.0)];
        for requested in [1, usize::MAX] {
            let error = select_format(&formats, Some(requested)).unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert_eq!(error.code, "invalid_camera_format");
            assert!(error.message.contains(&format!("Format index {requested}")));
            assert!(error.message.contains("1 format(s)"));
        }
    }

    #[test]
    fn phase1_camera_fresh_frame_gate_discards_first_post_setting_frame() {
        let mut gate = FreshFrameGate::new(Some(41));

        assert!(!gate.accepts(41), "the baseline frame is stale");
        assert!(
            !gate.accepts(42),
            "the first callback may already be in flight"
        );
        assert!(
            gate.accepts(43),
            "the second completed frame is attributable"
        );
        assert!(
            gate.accepts(44),
            "later monotonic frames remain attributable"
        );
    }

    #[test]
    fn phase1_camera_fresh_frame_gate_learns_a_baseline_when_mailbox_is_empty() {
        let mut gate = FreshFrameGate::new(None);

        assert!(
            !gate.accepts(7),
            "the first observed counter establishes a baseline"
        );
        assert!(
            !gate.accepts(7),
            "a duplicate callback is not a second frame"
        );
        assert!(
            gate.accepts(8),
            "one later counter proves a second completed frame"
        );
    }

    #[test]
    fn phase1_camera_fresh_frame_gate_rejects_counter_reset_and_does_not_overflow() {
        let mut reset = FreshFrameGate::new(Some(41));
        assert!(!reset.accepts(0));
        assert!(!reset.accepts(1));

        let mut upper_edge = FreshFrameGate::new(Some(i32::MAX - 1));
        assert!(!upper_edge.accepts(i32::MAX));
        assert!(
            !upper_edge.accepts(i32::MIN),
            "a wrapped counter must not look newer than the old stream"
        );

        let mut exactly_two = FreshFrameGate::new(Some(i32::MAX - 2));
        assert!(exactly_two.accepts(i32::MAX));
    }

    #[test]
    fn frame_arrivals_measure_the_period_of_consecutive_frames_only() {
        let mut arrivals = FrameArrivals::default();
        // OLS's arrival stamp is the arrival, not the (later) poll.
        assert_eq!(arrivals.observe(41, 99.8, 100.0), 99.8);
        assert_eq!(
            arrivals.observe(41, 99.8, 100.05),
            99.8,
            "one frame, one time"
        );
        assert_eq!(arrivals.interval_s(), None);
        assert_eq!(arrivals.observe(42, 103.9, 104.1), 103.9);
        assert!((arrivals.interval_s().unwrap() - 4.1).abs() < 1e-9);
        // A counter the poll skipped measures nothing new.
        assert_eq!(arrivals.observe(44, 112.1, 112.5), 112.1);
        assert!((arrivals.interval_s().unwrap() - 4.1).abs() < 1e-9);

        // Without a usable stamp the first poll that saw a frame stands in,
        // and a period is never taken across the two clock bases.
        let mut polled = FrameArrivals::default();
        assert_eq!(polled.observe(7, f64::NAN, 50.0), 50.0);
        assert_eq!(polled.observe(7, f64::NAN, 50.05), 50.0, "first sight wins");
        assert_eq!(polled.observe(8, 0.0, 52.0), 52.0);
        assert!((polled.interval_s().unwrap() - 2.0).abs() < 1e-9);
        assert_eq!(polled.observe(9, 53.5, 54.0), 53.5);
        assert!(
            (polled.interval_s().unwrap() - 2.0).abs() < 1e-9,
            "a stamp after a poll time measures nothing"
        );
    }

    #[test]
    fn only_controls_that_change_the_signal_are_exposure_settings() {
        use OlsCamOptionId::*;
        assert_eq!(
            exposure_setting(Exp, 2500.0),
            Some(("exposure_s".to_string(), serde_json::json!(2.5)))
        );
        assert_eq!(exposure_setting(Gain, 120.0).unwrap().0, "gain");
        assert_eq!(exposure_setting(BlackLevel, 10.0).unwrap().0, "offset");
        assert_eq!(exposure_setting(Gamma, 1.2).unwrap().0, "gamma");
        for id in [
            CoolerTarget,
            CoolerOn,
            FanOn,
            Temperature,
            Viewfinder,
            CaptureTarget,
            KeepImages,
            LiveStretch,
        ] {
            assert!(exposure_setting(id, 1.0).is_none(), "{id:?}");
        }
        assert!(exposure_setting(Gain, f64::NAN).is_none());
    }

    async fn equipment_test_state() -> (std::path::PathBuf, AppState) {
        let directory =
            std::env::temp_dir().join(format!("achernar-capture-gate-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&directory).unwrap();
        let database = directory.join("achernar.db");
        let local_store = crate::storage::local_store::LocalStore::open(database.to_str().unwrap())
            .await
            .unwrap();
        let mut focus = crate::config::FocusConfig::default();
        focus.models.quality_model_path = Some(
            directory
                .join("absent-model.onnx")
                .to_string_lossy()
                .into_owned(),
        );
        let state = AppState::new(
            focus,
            crate::config::CameraConfig::default(),
            local_store,
            crate::storage::frames_repo::FrameStore::new(directory.join("preview")),
            crate::storage::capture_store::CaptureStore::new(directory.join("captures")),
            "capture-gate-rig".to_string(),
            directory.join("data"),
            None,
        );
        (directory, state)
    }

    #[tokio::test]
    async fn capture_recovery_reserves_before_acquisition_and_allows_failed_retries() {
        let (directory, state) = equipment_test_state().await;
        for id in [
            json!(null),
            json!(4),
            json!(""),
            json!("bad id"),
            json!("a".repeat(65)),
        ] {
            let err =
                recovery::parse_request(json!({"exposure":1,"client_request_id":id})).unwrap_err();
            assert_eq!(err.code, "invalid_client_request_id");
        }
        let params =
            recovery::parse_request(json!({"exposure":1,"client_request_id":"A-b_3"})).unwrap();
        assert!(recovery::reserve(&state, "one", &params)
            .await
            .unwrap()
            .is_none());
        let err = recovery::reserve(&state, "two", &params).await.unwrap_err();
        assert_eq!(err.code, "capture_duplicate_request");
        assert_eq!(err.capture_id.as_deref(), Some("one"));
        let query = || serde_json::from_value(json!({"client_request_id":"A-b_3"})).unwrap();
        assert_eq!(
            recovery::lookup_value(&state, query()).await.unwrap()["status"],
            "queued"
        );
        recovery::finish(&state, "one", &Err(err)).await;
        assert_eq!(
            recovery::lookup_value(&state, query()).await.unwrap()["status"],
            "failed"
        );
        assert!(recovery::reserve(&state, "two", &params)
            .await
            .unwrap()
            .is_none());
        assert_eq!(
            recovery::lookup_value(&state, query()).await.unwrap()["capture_id"],
            "two"
        );
        drop(state);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn timed_abort_is_refused_without_waiting_for_the_camera() {
        let (directory, state) = equipment_test_state().await;
        let gate = state.acquisition.lock().await;
        assert_eq!(
            abort_exposure_value(&state, AbortExposure::default()).unwrap()["status"],
            "not_exposing"
        );
        {
            let mut runtime = state.camera_runtime.write().unwrap();
            runtime.activity = CameraActivity::Exposing;
            runtime.operation_id = Some("current".into());
        }
        let wrong = AbortExposure {
            capture_id: Some("stale".into()),
        };
        assert_eq!(
            abort_exposure_value(&state, wrong).unwrap()["status"],
            "not_exposing"
        );
        let err = abort_exposure_value(&state, AbortExposure::default()).unwrap_err();
        assert_eq!(err.status, StatusCode::CONFLICT);
        assert_eq!(err.code, "exposure_abort_unsupported");
        drop(gate);
        drop(state);
        std::fs::remove_dir_all(directory).unwrap();
    }

    /// H6: what the camera path reads from the sensor becomes the hub's
    /// camera-sensor fallback, flagged as such; reading no camera clears it.
    #[tokio::test]
    async fn a_camera_temperature_reading_feeds_the_hubs_flagged_fallback() {
        use crate::equipment::snapshot::TemperatureSourceKind;
        use crate::equipment::traits::EquipmentReader;

        let (directory, state) = equipment_test_state().await;
        assert!(state.equipment.ambient_temperature().value.is_none());
        state.camera_runtime.write().unwrap().camera_name = Some("ASI2600MM".into());
        publish_sensor_temperature(&state, Some(-10.0));
        let reading = state.equipment.ambient_temperature();
        assert!(reading.is_fresh());
        let value = reading.value.unwrap();
        assert_eq!(value.celsius, -10.0);
        assert_eq!(value.source, TemperatureSourceKind::CameraSensor);
        assert!(value.camera_sensor_fallback, "never an ambient source");
        assert_eq!(value.identity_key.as_deref(), Some("ASI2600MM"));
        // No camera connected: the (blocking-thread) read finds nothing and
        // clears the fallback instead of leaving an old value behind.
        let read = read_temperature_blocking(&state).await;
        assert_eq!(read.0, None);
        assert!(state.equipment.ambient_temperature().value.is_none());

        let pool = state.local_store.pool().clone();
        drop(state);
        pool.close().await;
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn an_automatic_capture_is_refused_with_423_while_a_resume_block_is_active() {
        use crate::equipment::resume::BlockRequest;
        use crate::equipment::snapshot::ResumeBlockKind;
        use crate::equipment::traits::EquipmentReader;

        let (directory, state) = equipment_test_state().await;
        state
            .equipment
            .raise_block(BlockRequest::new(ResumeBlockKind::Estop, "operator e-stop"));
        let automatic: CaptureParams = serde_json::from_value(serde_json::json!({
            "exposure": 1.0,
            "source": {"kind": "trigger", "rule": "sequence"},
        }))
        .unwrap();
        let error = perform_capture(state.clone(), automatic).await.unwrap_err();
        assert_eq!(error.status, StatusCode::LOCKED);
        assert_eq!(error.code, "resume_block_active");
        // Refused before the camera was marked exposing, and recorded as a
        // failed attempt with its source.
        {
            let runtime = state.camera_runtime.read().unwrap();
            assert_eq!(runtime.activity, CameraActivity::Disconnected);
            assert!(runtime.operation_id.is_none());
        }
        let attempts: Vec<(String, String)> =
            sqlx::query_as("SELECT status, requested_json FROM capture_attempts")
                .fetch_all(state.local_store.pool())
                .await
                .unwrap();
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].0, "failed");
        let requested: serde_json::Value = serde_json::from_str(&attempts[0].1).unwrap();
        assert_eq!(requested["source"]["kind"], "trigger");

        // The operator's capture passes the gate and reaches the camera
        // lookup (no camera here: 412), then releases everything it held.
        let operator: CaptureParams =
            serde_json::from_value(serde_json::json!({"exposure": 1.0})).unwrap();
        let error = perform_capture(state.clone(), operator).await.unwrap_err();
        assert_eq!(error.status, StatusCode::PRECONDITION_FAILED);
        assert!(state.equipment.gate().is_idle(), "camera domain released");
        assert!(!state.equipment.busy().borrow().exposing);
        let (frames,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM frames")
            .fetch_one(state.local_store.pool())
            .await
            .unwrap();
        assert_eq!(frames, 0);

        let pool = state.local_store.pool().clone();
        drop(state);
        pool.close().await;
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn preview_stop_waits_for_reader_but_rejects_replaced_stream() {
        let (directory, state) = equipment_test_state().await;
        state.camera_runtime.write().unwrap().activity = CameraActivity::Streaming;
        let gate = state.acquisition.lock().await;
        let (stop, _) = tokio::join!(stop_stream_control(&state), async {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            drop(gate);
        });
        // The gate released normally, so the test reaches the absent camera.
        assert_eq!(stop.unwrap_err().code, "camera_not_connected");
        let gate = state.acquisition.lock().await;
        let (stop, _) = tokio::join!(stop_stream_control(&state), async {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            state.clear_camera_observations();
            drop(gate);
        });
        assert_eq!(stop.unwrap_err().code, "camera_busy");
        state.camera_runtime.write().unwrap().activity = CameraActivity::Exposing;
        let _gate = state.acquisition.lock().await;
        assert_eq!(
            stop_stream_control(&state).await.unwrap_err().code,
            "exposure_abort_unsupported"
        );
        drop(_gate);
        drop(state);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn mono16_preview_preserves_source_and_rejects_bad_geometry() {
        let bytes: Vec<_> = [0_u16, 12, 0xffff]
            .into_iter()
            .flat_map(|level| std::iter::repeat(level).take(64))
            .flat_map(u16::to_ne_bytes)
            .collect();
        let mut frame = FrameData {
            stream_generation: 1,
            format: OlsStreamType::Mono16,
            bayer: crate::hardware::ols_ffi::OlsBayerType::Na,
            frame_counter: 1,
            unix_timestamp: 1.0,
            width: 8,
            height: 24,
            data: bytes.clone(),
            source: None,
            saturation_adu: None,
            sensor_descriptor: None,
        };
        let preview = image::load_from_memory(&encode_frame_jpeg(&frame).unwrap())
            .unwrap()
            .to_luma8();
        assert_eq!(preview.dimensions(), (8, 24));
        for (y, expected) in [(4, 0), (12, 20), (20, 255)] {
            assert!(preview.get_pixel(4, y)[0].abs_diff(expected) <= 2);
        }
        assert_eq!(frame.data, bytes);
        frame.data.pop();
        assert!(encode_frame_jpeg(&frame).is_none());
        frame.width = -1;
        assert!(encode_frame_jpeg(&frame).is_none());
    }

    #[test]
    fn phase1_camera_format_info_reports_preview_capture_and_mode_truthfully() {
        struct Case {
            format: OlsStreamType,
            framerate: f32,
            previewable: bool,
            capture_supported: bool,
            mode: &'static str,
        }

        let cases = [
            Case {
                format: OlsStreamType::Mjpeg,
                framerate: 30.0,
                previewable: true,
                capture_supported: true,
                mode: "liveview",
            },
            Case {
                format: OlsStreamType::Mono8,
                framerate: -1.0,
                previewable: true,
                capture_supported: true,
                mode: "liveview",
            },
            Case {
                format: OlsStreamType::Mono16,
                framerate: 0.0,
                previewable: true,
                capture_supported: true,
                mode: "still",
            },
            Case {
                format: OlsStreamType::Yuv2,
                framerate: 30.0,
                previewable: false,
                capture_supported: false,
                mode: "liveview",
            },
            Case {
                format: OlsStreamType::Rgb48,
                framerate: 0.0,
                previewable: false,
                capture_supported: false,
                mode: "still",
            },
        ];

        for (index, case) in cases.iter().enumerate() {
            let mut format = stream_format(case.format, 1024, 768, 2, case.framerate);
            format.roi_num = 3;
            format.roi_den = 4;
            let info = format_info(index, &format);

            assert_eq!(info.index, index);
            assert_eq!(info.id, format!("format-{index}"));
            assert_eq!(info.width, 1024);
            assert_eq!(info.height, 768);
            assert_eq!(info.bin, 2);
            assert_eq!(info.roi_num, 3);
            assert_eq!(info.roi_den, 4);
            assert_eq!(info.previewable, case.previewable, "{:?}", case.format);
            assert_eq!(
                info.capture_supported, case.capture_supported,
                "{:?}",
                case.format
            );
            assert_eq!(info.mode, case.mode, "{:?}", case.format);
        }
    }
}
