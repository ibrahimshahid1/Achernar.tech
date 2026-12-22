use axum::{
    body::{to_bytes, Body},
    http::{Method, Request},
    Router,
};
use serde_json::{json, Value};
use tower::Service;

use super::*;
use crate::{
    api::equipment_tests,
    fits::{encode_capture_with, FitsMeta},
    hardware::{
        camera::FrameData,
        ols_ffi::{OlsBayerType, OlsStreamType},
    },
    storage::{
        capture_store::{AssetRole, PendingAsset, PendingCapture, TemperatureState},
        sessions_repo::{self, NewSession},
    },
};

const EXPOSURE_START: f64 = 1_785_636_000.0;

async fn request(app: &Router, method: Method, path: &str) -> Response {
    app.clone()
        .call(
            Request::builder()
                .method(method)
                .uri(format!("/api/v1/library/{path}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
}

async fn get_json(app: &Router, path: &str, status: StatusCode) -> Value {
    let response = request(app, Method::GET, path).await;
    let actual = response.status();
    let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    assert_eq!(actual, status, "{path}: {}", String::from_utf8_lossy(&body));
    serde_json::from_slice(&body).unwrap()
}

fn mono_fits(width: i32, height: i32) -> PendingAsset {
    let row: Vec<u8> = (0..width)
        .flat_map(|x| if x < width / 2 { 1100_u16 } else { 1400_u16 }.to_le_bytes())
        .collect();
    let frame = FrameData {
        stream_generation: 1,
        format: OlsStreamType::Mono16,
        bayer: OlsBayerType::Na,
        frame_counter: 1,
        unix_timestamp: EXPOSURE_START,
        width,
        height,
        data: row.repeat(height as usize),
        source: None,
        saturation_adu: None,
        sensor_descriptor: None,
    };
    let metadata = FitsMeta {
        exposure_s: 0.3,
        gain: 0,
        temperature_c: f64::NAN,
        binning: 1,
        instrument: "Library fixture".into(),
        date_obs: "2026-08-10T03:00:00Z".into(),
        iso: None,
        shutter_label: None,
        source_file: None,
        calibration: None,
    };
    PendingAsset::new(
        AssetRole::SensorFits,
        "capture.fits",
        "application/fits",
        encode_capture_with(&frame, &metadata, &[]).unwrap(),
    )
    .with_dimensions(width.into(), height.into(), 16)
}

async fn capture(state: &AppState, id: &str, session_id: Option<&str>, assets: Vec<PendingAsset>) {
    state
        .capture_store
        .persist_capture(
            state.local_store.pool(),
            PendingCapture {
                capture_id: format!("capture-{id}"),
                frame_id: id.to_string(),
                session_id: session_id.map(ToOwned::to_owned),
                rig_id: state.rig_id.clone(),
                camera_name: Some("Archive fixture".into()),
                driver_name: Some("test".into()),
                capture_type: "light".into(),
                exposure_started_at: EXPOSURE_START,
                exposure_completed_at: EXPOSURE_START + 0.3,
                requested_exposure_s: 0.3,
                requested_gain: None,
                applied_exposure_s: 0.3,
                iso: None,
                shutter_label: None,
                offset_val: None,
                binning: 1,
                filter_name: None,
                focuser_position: None,
                temperature: None,
                temperature_source: None,
                temperature_state: TemperatureState::Missing,
                acquisition: json!({"quality": {"hfr": 2.5, "star_count": 24}}),
                assets,
            },
        )
        .await
        .unwrap();
}

fn app(state: &AppState) -> Router {
    Router::new()
        .nest("/api/v1", crate::api_router())
        .with_state(state.clone())
}

#[tokio::test]
async fn paginates_committed_frames_and_preserves_real_session_associations() {
    let (directory, state) = equipment_tests::state().await;
    let pool = state.local_store.pool();
    sessions_repo::open(
        pool,
        &NewSession {
            id: "s1".into(),
            name: Some("Nebula session".into()),
            target_name: Some("M42".into()),
            started_at: Some("2026-08-10T03:00:00Z".parse().unwrap()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    sqlx::query("INSERT INTO sessions (id, started_at) VALUES ('s0', '2026-08-10 01:00:00')")
        .execute(pool)
        .await
        .unwrap();
    capture(&state, "frame-z", Some("s1"), vec![mono_fits(24, 12)]).await;
    capture(&state, "frame-a", None, vec![mono_fits(24, 12)]).await;
    capture(&state, "frame-orphan", None, vec![mono_fits(24, 12)]).await;
    sqlx::query("UPDATE frames SET session_id = 'missing-session', quality_json = '{' WHERE id = 'frame-orphan'").execute(pool).await.unwrap();
    sqlx::query(
        "INSERT INTO frames (id, local_path, captured_at, capture_id, capture_status) VALUES
         ('preserved-focus', '/hidden.png', '2027-01-01', NULL, 'committed'),
         ('incomplete', '/hidden.raw', '2027-01-01', 'capture-incomplete', 'native_incomplete'),
         ('corrupt', '/hidden.raw', '2027-01-01', 'capture-corrupt', 'corrupt')",
    )
    .execute(pool)
    .await
    .unwrap();
    let app = app(&state);

    let capabilities = get_json(&app, "capabilities", StatusCode::OK).await;
    assert_eq!(capabilities["read_only"], true);
    assert_eq!(capabilities["review_persistence"], false);
    let sessions = get_json(&app, "sessions?limit=1", StatusCode::OK).await;
    assert_eq!(sessions["items"][0]["id"], "s1");
    assert_eq!(sessions["items"][0]["frame_count"], 1);
    let cursor = sessions["next_cursor"].as_str().unwrap();
    let sessions = get_json(
        &app,
        &format!("sessions?limit=1&cursor={cursor}"),
        StatusCode::OK,
    )
    .await;
    assert_eq!(sessions["items"][0]["id"], "s0");
    assert_eq!(
        sessions["items"][0]["started_at"],
        "2026-08-10T01:00:00.000Z"
    );
    assert_eq!(sessions["items"][0]["frame_count"], 0);
    assert_eq!(sessions["next_cursor"], Value::Null);

    let first = get_json(&app, "frames?limit=1", StatusCode::OK).await;
    let frame = &first["items"][0];
    assert_eq!(frame["id"], "frame-z");
    assert_eq!(frame["capture_id"], "capture-frame-z");
    assert_eq!(frame["session_available"], true);
    assert_eq!(frame["hfr"], 2.5);
    assert_eq!(frame["fwhm"], Value::Null);
    assert_eq!(frame["star_count"], 24);
    assert!(frame.get("local_path").is_none());
    let cursor = first["next_cursor"].as_str().unwrap();
    let rest = get_json(
        &app,
        &format!("frames?limit=2&cursor={cursor}"),
        StatusCode::OK,
    )
    .await;
    assert_eq!(rest["items"].as_array().unwrap().len(), 2);
    assert_eq!(rest["items"][0]["id"], "frame-orphan");
    assert_eq!(rest["items"][0]["hfr"], Value::Null);
    assert_eq!(rest["items"][1]["id"], "frame-a");
    assert_eq!(rest["next_cursor"], Value::Null);

    let scoped = get_json(&app, "frames?scope=session&session_id=s1", StatusCode::OK).await;
    assert_eq!(scoped["items"].as_array().unwrap().len(), 1);
    let unassigned = get_json(&app, "frames?scope=unassigned", StatusCode::OK).await;
    assert_eq!(unassigned["items"].as_array().unwrap().len(), 2);
    assert_eq!(unassigned["items"][0]["session_id"], "missing-session");
    assert_eq!(unassigned["items"][0]["session_available"], false);
    assert_eq!(unassigned["items"][1]["session_id"], Value::Null);
    assert_eq!(unassigned["items"][1]["session_available"], false);

    let missing = get_json(
        &app,
        "frames?scope=session&session_id=missing-session",
        StatusCode::NOT_FOUND,
    )
    .await;
    assert_eq!(missing["error"]["code"], "library_session_not_found");
    for path in [
        "frames?limit=101",
        "frames?cursor=invalid",
        "frames?scope=session",
        "frames?scope=unassigned&session_id=s1",
    ] {
        let invalid = get_json(&app, path, StatusCode::BAD_REQUEST).await;
        assert_eq!(invalid["error"]["code"], "library_invalid_query");
    }
    assert_eq!(
        request(&app, Method::POST, "frames").await.status(),
        StatusCode::METHOD_NOT_ALLOWED
    );
    drop(app);
    equipment_tests::cleanup(directory, state).await;
}

#[tokio::test]
async fn lists_only_asset_metadata_and_renders_a_real_bounded_sensor_thumbnail() {
    let (directory, state) = equipment_tests::state().await;
    capture(
        &state,
        "frame-sensor",
        None,
        vec![
            mono_fits(1280, 32),
            PendingAsset::new(
                AssetRole::AnalysisDescriptor,
                "analysis.json",
                "application/json",
                b"{}".to_vec(),
            ),
        ],
    )
    .await;
    capture(
        &state,
        "frame-raw",
        None,
        vec![PendingAsset::new(
            AssetRole::NativeRaw,
            "camera.cr3",
            "image/x-canon-cr3",
            b"native archive only".to_vec(),
        )],
    )
    .await;
    let app = app(&state);
    let frames = get_json(&app, "frames", StatusCode::OK).await;
    assert_eq!(frames["items"][0]["thumbnail_available"], true);
    assert_eq!(frames["items"][1]["thumbnail_available"], false);
    let first = get_json(&app, "frames/frame-sensor/assets?limit=1", StatusCode::OK).await;
    let cursor = first["next_cursor"].as_str().unwrap();
    let rest = get_json(
        &app,
        &format!("frames/frame-sensor/assets?cursor={cursor}"),
        StatusCode::OK,
    )
    .await;
    assert_eq!(rest["next_cursor"], Value::Null);
    let mut roles: Vec<_> = [&first["items"][0], &rest["items"][0]]
        .into_iter()
        .map(|asset| {
            assert!(asset["byte_length"].as_u64().unwrap() > 0);
            assert!(asset.get("relative_path").is_none());
            assert!(asset.get("original_filename").is_none());
            asset["role"].as_str().unwrap()
        })
        .collect();
    roles.sort_unstable();
    assert_eq!(roles, ["analysis_descriptor", "sensor_fits"]);

    let response = request(&app, Method::GET, "frames/frame-sensor/thumbnail").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "image/jpeg");
    let jpeg = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let pixels = image::load_from_memory(&jpeg).unwrap().to_luma8();
    assert_eq!(pixels.dimensions(), (640, 16));
    assert!(pixels[(160, 8)][0] < 16 && pixels[(480, 8)][0] > 240);

    let raw = get_json(&app, "frames/frame-raw/thumbnail", StatusCode::NOT_FOUND).await;
    assert_eq!(raw["error"]["code"], "library_thumbnail_unavailable");
    let missing = get_json(&app, "frames/unknown/assets", StatusCode::NOT_FOUND).await;
    assert_eq!(missing["error"]["code"], "library_frame_not_found");
    drop(app);
    equipment_tests::cleanup(directory, state).await;
}

#[tokio::test]
async fn thumbnail_refuses_outside_paths_and_changed_committed_bytes() {
    let (directory, state) = equipment_tests::state().await;
    capture(&state, "frame-unsafe", None, vec![mono_fits(24, 12)]).await;
    let pool = state.local_store.pool();
    let original: String = sqlx::query_scalar(
        "SELECT relative_path FROM frame_assets WHERE frame_id = 'frame-unsafe'",
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let canonical = state.capture_store.root().join(&original);
    let outside = directory.join("outside.fits");
    std::fs::copy(&canonical, &outside).unwrap();
    let app = app(&state);
    let mut paths = vec![
        "../outside.fits".to_string(),
        outside.to_string_lossy().into_owned(),
    ];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            &outside,
            state.capture_store.root().join("outside-link.fits"),
        )
        .unwrap();
        paths.push("outside-link.fits".into());
    }
    for path in paths {
        sqlx::query("UPDATE frame_assets SET relative_path = ? WHERE frame_id = 'frame-unsafe'")
            .bind(path)
            .execute(pool)
            .await
            .unwrap();
        let unsafe_path =
            get_json(&app, "frames/frame-unsafe/thumbnail", StatusCode::NOT_FOUND).await;
        assert_eq!(
            unsafe_path["error"]["code"],
            "library_thumbnail_unavailable"
        );
    }

    sqlx::query("UPDATE frame_assets SET relative_path = ? WHERE frame_id = 'frame-unsafe'")
        .bind(original)
        .execute(pool)
        .await
        .unwrap();
    let mut contents = std::fs::read(&canonical).unwrap();
    *contents.last_mut().unwrap() = 123;
    std::fs::write(&canonical, contents).unwrap();
    let changed = get_json(&app, "frames/frame-unsafe/thumbnail", StatusCode::NOT_FOUND).await;
    assert_eq!(changed["error"]["code"], "library_thumbnail_unavailable");
    drop(app);
    equipment_tests::cleanup(directory, state).await;
}
