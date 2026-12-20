use serde_json::{json, Value};

use crate::state::AppState;

/// The `/status` and `TELEMETRY_UPDATE` snapshot (spec §2.13). It reads only
/// the device registry (kept current by the camera probe and the equipment
/// workers' projectors) and the hub's watches; it never enters a native SDK,
/// never waits on a device slot and never calls a driver.
pub fn equipment_status(state: &AppState) -> Value {
    use crate::equipment::traits::EquipmentReader;
    use crate::hardware::health::DeviceKind;
    // Never enter a native SDK on a telemetry or HTTP status path. Health
    // workers own passive probes; their registry is the connection authority.
    let devices = state.devices.read().unwrap().clone();
    let camera_status = {
        let _barrier = state.camera_observation_barrier.lock().unwrap();
        let runtime = state.camera_runtime.read().unwrap().clone();
        let generation = state.current_camera_generation();
        let frame = state.latest_frame.lock().unwrap().clone();
        let frame_info = frame
            .filter(|f| f.stream_generation == generation && runtime.streaming)
            .map(|f| {
                json!({"stream_generation":f.stream_generation, "frame_counter":f.frame_counter,
                "width":f.width, "height":f.height, "format":format!("{:?}",f.format),
                "timestamp":f.unix_timestamp})
            });
        runtime.connection_id.as_ref().filter(|id| devices.connection_id(DeviceKind::Camera).as_ref()==Some(id)).map(|_| {
            json!({"connected":true, "connection_id":runtime.connection_id, "name":runtime.camera_name,
                "driver_id":runtime.driver_id,"device_index":runtime.device_index,"status":runtime.activity,
                "temperature":runtime.temperature_c,"cooling":runtime.cooler_on,
                "capture_actions":["camera.capture_result","camera.abort_exposure"],
                "exposure_abortable":runtime.activity==crate::state::CameraActivity::Exposing && runtime.bulb.open(),
                "exposure_s":runtime.exposure_duration_s, "operation_id":runtime.operation_id,
                "exposing":runtime.activity==crate::state::CameraActivity::Exposing,
                "streaming":runtime.streaming,"progress":runtime.exposure_progress(chrono::Utc::now()),
                "last_error":runtime.last_error,"latest_frame":frame_info})
        })
    };
    let mount_status = devices.snapshot(DeviceKind::Mount);
    let focuser_status = devices.snapshot(DeviceKind::Focuser);
    let filter_status = devices.snapshot(DeviceKind::FilterWheel);
    let guiding = devices.snapshot(DeviceKind::Guider);
    let rotator = devices.snapshot(DeviceKind::Rotator);
    let cover = devices.snapshot(DeviceKind::CoverCalibrator);
    let switch = devices.snapshot(DeviceKind::Switch);
    let weather = devices.snapshot(DeviceKind::Weather);
    let safety_monitor = devices.snapshot(DeviceKind::SafetyMonitor);
    let dome = devices.snapshot(DeviceKind::Dome);
    let any_device = camera_status.is_some()
        || [
            &mount_status,
            &focuser_status,
            &filter_status,
            &guiding,
            &rotator,
            &cover,
            &switch,
            &weather,
            &safety_monitor,
            &dome,
        ]
        .iter()
        .any(|block| block.is_some());
    // The hub's watches: lock-free reads of the busy set (H20) and the
    // active resume blocks (H22).
    let busy = serde_json::to_value(*state.equipment.busy().borrow()).unwrap_or(Value::Null);
    let resume_blocks = serde_json::to_value(state.equipment.resume_blocks().borrow().clone())
        .unwrap_or(Value::Null);
    // The combined safety state (SafetyGate), from the same watch reads.
    let safety = crate::api::safety::status_block(state);
    json!({"connected":any_device,
        "camera":camera_status,"mount":mount_status,"focuser":focuser_status,"filter_wheel":filter_status,
        "guider":guiding,"guiding":guiding,"rotator":rotator,"cover_calibrator":cover,"switch":switch,
        "weather":weather,"safety_monitor":safety_monitor,"dome":dome,
        "busy":busy,"resume_blocks":resume_blocks,"safety":safety,
        "device_health":devices.0})
}

/// `EQUIPMENT_EVENT {event}` (§2.13): one equipment event for the telemetry
/// WebSocket and the relay upstream. Guide steps are included; consumers may
/// throttle them.
pub fn equipment_event_message(event: &crate::equipment::events::EquipmentEvent) -> Value {
    json!({
        "type": "EQUIPMENT_EVENT",
        "event": event,
    })
}

pub fn telemetry_event(state: &AppState) -> Value {
    let status = equipment_status(state);
    let observation = state
        .vision_observation
        .read()
        .ok()
        .and_then(|obs| obs.clone());
    let block = |key: &str| status.get(key).cloned().unwrap_or(Value::Null);
    json!({
        "type": "TELEMETRY_UPDATE",
        "timestamp": chrono::Utc::now().timestamp(),
        "payload": {
            "camera": block("camera"),
            "mount": block("mount"),
            "focuser": block("focuser"),
            "filter_wheel": block("filter_wheel"),
            "device_health": status.get("device_health").cloned().unwrap_or_else(||json!({})),
            // Null until a guider is connected and reports: 0.00" RMS from a
            // subsystem that does not exist would read as perfect guiding.
            "guiding": block("guiding"),
            "rotator": block("rotator"),
            "cover_calibrator": block("cover_calibrator"),
            "switch": block("switch"),
            "weather": block("weather"),
            "safety_monitor": block("safety_monitor"),
            "dome": block("dome"),
            "busy": block("busy"),
            "resume_blocks": block("resume_blocks"),
            "safety": block("safety"),
            "ai": {
                // Null (not 0.0) when there is no valid measurement — 0 HFR would
                // read as perfect focus on a blank frame. The same reasoning
                // applies to every field below: an absent observation is not a
                // clear sky, not an empty star field, and not a zero exposure.
                "focus_hfr": observation.as_ref().and_then(|obs| obs.hfr_px),
                "cloud_prob": observation.as_ref().and_then(|obs| obs.cloud_probability),
                "star_count": observation.as_ref().and_then(|obs| obs.measured_star_count()),
                "star_count_used": observation.as_ref().map(|obs| obs.star_count_used),
                // False here means "we looked and the observation was not
                // usable". Null means we never looked at all.
                "observation_valid": observation.as_ref().map(|obs| obs.observation_valid),
                // Not implemented. Null rather than a plausible exposure time.
                "recommended_exposure": Value::Null,
            },
        }
    })
}
