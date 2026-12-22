use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::State,
    response::Response,
    routing::{get, post},
    Router,
};
use std::net::{IpAddr, SocketAddr};
use tokio::time::{interval, Duration};
use tower_http::cors::CorsLayer;
use tracing::{info, Level};

mod ai;
mod api;
mod cloud_client;
mod config;
mod control;
mod equipment;
mod error;
mod filter_wheel;
mod fits;
mod focus;
mod hardware;
mod models;
mod mount;
mod processing;
mod preview;
mod relay_commands;
mod state;
mod storage;
mod telemetry;
mod telemetry_log;
mod vision;

use state::AppState;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize tracing
    tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_target(false)
        .init();

    info!("Starting Achernar Daemon v{}", env!("CARGO_PKG_VERSION"));

    // Report OLS bridge version, and refuse to run against a bridge whose
    // struct layouts do not match the FFI declarations this binary was built
    // with. A mismatch links cleanly and then reads frames at the wrong
    // offsets, which looks like a driver bug rather than a stale build.
    unsafe {
        let ver = std::ffi::CStr::from_ptr(hardware::ols_ffi::ols_bridge_version());
        info!("OLS Bridge version: {}", ver.to_string_lossy());
    }
    match hardware::camera::check_abi() {
        Ok(v) => info!("OLS Bridge ABI: v{v}"),
        Err(e) => {
            tracing::error!("{e}");
            return Err(e.into());
        }
    }

    // Report RAW decode support at startup, not on the first failed capture.
    // Without LibRaw a DSLR still connects, streams and fires the shutter — it
    // just archives containers nothing downstream can read, which looks like a
    // pipeline bug rather than a missing build dependency.
    if hardware::raw_decode::libraw_available() {
        info!("RAW decode: LibRaw available (CR2/CR3/RW2/NEF/ARW → FITS)");
    } else {
        tracing::warn!(
            "RAW decode: LibRaw NOT compiled into the bridge. RAW captures will be \
             archived but no FITS will be derived. macOS: `brew install libraw`, \
             Debian/Ubuntu: `apt install libraw-dev`, then rebuild."
        );
    }

    // Load achernar.toml configuration (falls back to defaults if absent).
    // Section 5.4 — the daemon now honors achernar.toml, not just env vars.
    // Set ACHERNAR_CONFIG to point at a specific file, otherwise ./achernar.toml.
    let config = config::AchernarConfig::load().unwrap_or_default();
    // Cross-section rules (e.g. `[focus] hfr_source = "fqe_prototype"` needs
    // `[vision.fqe] prototype = true`): refuse to start rather than run a
    // configuration nobody chose.
    if let Err(reason) = config.validate() {
        tracing::error!("Invalid configuration: {reason}");
        return Err(anyhow::anyhow!("invalid configuration: {reason}"));
    }
    if config.vision.fqe.prototype {
        tracing::warn!(
            "[vision.fqe] prototype = true: an F-006 FQE prototype bundle may run (not \
             qualified for R50/Z114; classical HFR stays the authority); autofocus \
             hfr_source = {}",
            config.focus.hfr_source.as_str()
        );
    }
    info!(
        "Config: daemon.port={}, log_level={}, focus.safety.max_position={}, mount.max_slew_rate={}",
        config.daemon.port,
        config.daemon.log_level,
        config.focus.safety.max_position,
        config.mount.max_slew_rate
    );

    // Create shared application state and local offline store.
    let local_store = storage::local_store::LocalStore::open(&config.storage.database_path).await?;
    info!("Local SQLite store ready: {}", config.storage.database_path);
    let frames_dir = config.storage.frames_dir();
    let frame_store = storage::frames_repo::FrameStore::new(&frames_dir);
    info!("Frame store ready: {}", frames_dir);

    // Captures live under <frames_dir>/captures, sharded rig/night/session/frame.
    let capture_root = std::path::Path::new(&frames_dir).join("captures");
    let capture_store = storage::capture_store::CaptureStore::new(&capture_root);
    info!("Capture store ready: {}", capture_root.display());

    // Clean up whatever the last run left behind before anything can read it:
    // interrupted staging directories, committed rows whose files vanished,
    // and capture attempts that never finished.
    match capture_store.reconcile(local_store.pool()).await {
        Ok(report) if report.is_clean() => info!("Capture store reconciled: clean"),
        Ok(report) => tracing::warn!(
            "Capture store reconciled: {} partial(s) removed, {} frame(s) marked corrupt, \
             {} attempt(s) closed as failed",
            report.partials_removed,
            report.frames_marked_corrupt,
            report.attempts_failed
        ),
        Err(e) => tracing::error!("Capture store reconciliation failed: {e}"),
    }

    let rig_id = std::env::var("ACHERNAR_RIG_ID").unwrap_or_else(|_| "local-rig".to_string());
    info!("Rig id: {rig_id}");

    match config.camera.saturation_adu {
        Some(v) => info!("Sensor saturation: {v} ADU (from [camera] saturation_adu)"),
        None => tracing::warn!(
            "Sensor saturation unknown: [camera] saturation_adu is unset, so the star \
             saturation gate cannot run on 16-bit streams and will report itself as not \
             performed. A 14-bit body should set 16383."
        ),
    }

    // Optics from the `rigs` row. Consulted before the operator is asked to
    // restate focal ratio and pixel size in achernar.toml — those columns have
    // been in the schema since migration 002, and a second place to type the
    // same facts is the friction that keeps drift forecasting switched off.
    let rig_optics =
        match storage::device_profiles_repo::load_rig_optics(local_store.pool(), &rig_id).await {
            Ok(Some(optics)) => {
                info!("Rig optics: {optics:?}");
                Some(optics)
            }
            Ok(None) => {
                info!("No `rigs` row for {rig_id}; optics must come from achernar.toml");
                None
            }
            Err(e) => {
                tracing::warn!("Could not read rig optics: {e}");
                None
            }
        };

    let plate_solver = processing::plate_solver::PlateSolver::from_config(&config.plate_solve);
    match plate_solver.status() {
        status if status.available => info!(
            "Plate solver: ASTAP at {} ({})",
            status.executable.unwrap_or_default(),
            match status.executable_source {
                Some(processing::plate_solver::ExecutableSource::Configured) => {
                    "from [plate_solve] astap_path"
                }
                _ => "found at a standard install location",
            }
        ),
        status => tracing::warn!(
            "Plate solving unavailable: {}",
            status.unavailable_reason.unwrap_or_default()
        ),
    }

    // The equipment layer (spec §2.10): configuration, recorder, astro and
    // the camera hook. It opens no device and broadcasts nothing (D13).
    let equipment_configs = config.equipment_configs();
    for warning in config.equipment_warnings() {
        tracing::warn!("equipment config: {warning}");
    }
    let site = config.site.site().ok().flatten();
    let equipment_store = local_store.clone();
    let app_state = AppState::new(
        config.focus.clone(),
        config.camera.clone(),
        local_store,
        frame_store,
        capture_store,
        rig_id,
        config.storage.data_dir(),
        rig_optics,
    )
    .with_plate_solver(plate_solver)
    .with_auto_solve(&config.plate_solve)
    .with_background_settings(config.vision.background.clone())
    .with_star_gate_settings(config.vision.star_gates)
    .with_fqe_prototype(config.vision.fqe.prototype)
    .with_equipment(&equipment_configs, site, Some(equipment_store));
    // Sequence numbers continue from the journal (§4.3).
    match storage::equipment_events_repo::max_seq(app_state.local_store.pool()).await {
        Ok(Some(max)) => app_state.equipment.bus().continue_after(max),
        Ok(None) => {}
        Err(e) => tracing::warn!("Could not read the equipment journal's last seq: {e}"),
    }
    // The plate-solve trigger follows the equipment bus from boot (M-3),
    // from the continued sequence numbers. A disabled trigger starts nothing.
    mount::auto_solve::attach(&app_state);
    hardware::health::spawn(app_state.clone());
    cloud_client::spawn_if_configured(app_state.clone());
    vision::vision_loop::spawn(app_state.clone(), 1.0);
    vision::coc_shadow::spawn(app_state.clone());

    let app = Router::new()
        .route("/health", get(health_check))
        .nest("/api/v1", api_router())
        .route("/ws/telemetry", get(telemetry_ws_handler))
        .layer(CorsLayer::permissive())
        .with_state(app_state.clone());

    // Bind to port
    let port = std::env::var("ACHERNAR_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(config.daemon.port);

    let host = std::env::var("ACHERNAR_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let ip: IpAddr = host.parse()?;
    let addr = SocketAddr::from((ip, port));
    info!("Daemon listening on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    // §2.15: refuse new gated commands, halt focuser moves, stop jogs, abort
    // Achernar slews, never park; close the connection rows and flush the
    // recorder, each within 2 s.
    let hub = app_state.equipment.clone();
    let _ = tokio::task::spawn_blocking(move || hub.shutdown(Duration::from_secs(2))).await;
    if let Some(recorder) = app_state.equipment_ctx.recorder() {
        if let Err(e) = recorder
            .shutdown(chrono::Utc::now(), Duration::from_secs(2))
            .await
        {
            tracing::warn!("Equipment recorder shutdown: {e}");
        }
    }

    Ok(())
}

/// The `/api/v1` routes. The interop tests serve this same router
/// (`equipment/testing/interop.rs`), so they exercise the binary's routes.
fn api_router() -> Router<AppState> {
    Router::new()
        .route("/status", get(api::get_status))
        .route("/drivers", get(api::get_driver_capabilities))
        .route("/commands", get(api::get_commands))
        .route("/discover", post(api::discover_devices))
        .route("/connect", post(api::connect_equipment))
        .route("/disconnect", post(api::disconnect_equipment))
        .route("/coc/status", get(api::coc::status))
        .route("/coc/configure", post(api::coc::configure))
        .route("/coc/save-sample", post(api::coc::save))
        .route("/coc/freeze-sample", post(api::coc::freeze))
        .nest("/camera", camera_routes())
        .nest("/mount", mount_routes())
        .nest("/focuser", focuser_routes())
        .nest("/filter-wheel", filter_wheel_routes())
        .nest("/guider", guider_routes())
        .route("/weather", get(api::weather::status))
        .route("/safety", get(api::safety::status))
        .nest("/equipment", equipment_routes())
        .nest("/focus", focus_routes())
        .nest("/library", api::library::routes())
        .nest("/platesolve", platesolve_routes())
}

/// SIGINT/SIGTERM, or a Windows console close (Ctrl+C).
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown requested");
}

async fn health_check() -> &'static str {
    "OK"
}

fn camera_routes() -> Router<AppState> {
    Router::new()
        .route("/", get(api::camera::get_camera_descriptor))
        .route("/capture", post(api::camera::capture))
        .route("/captures", get(api::camera::recovery::lookup))
        .route("/exposure/abort", post(api::camera::abort_exposure))
        .route("/abort", post(api::camera::abort))
        .route("/snapshot", post(api::camera::snapshot))
        .route(
            "/parameters",
            get(api::camera::get_parameters).post(api::camera::set_parameter),
        )
        .route("/formats", get(api::camera::get_formats))
        .route("/stream/start", post(api::camera::start_stream))
        .route("/stream/stop", post(api::camera::stop_stream))
        .route("/stream/mjpeg", get(api::camera::stream_mjpeg))
        .route("/stream", get(camera_stream_ws))
}

fn mount_routes() -> Router<AppState> {
    Router::new()
        .route("/", get(api::mount::descriptor))
        .route("/slew", post(api::mount::slew))
        .route("/slew-target", post(api::mount::slew_target))
        .route("/sync", post(api::mount::sync))
        .route("/park", post(api::mount::park))
        .route("/unpark", post(api::mount::unpark))
        .route("/home", post(api::mount::home))
        .route("/center", post(api::mount::center))
        .route("/abort", post(api::mount::abort))
        .route("/tracking", post(api::mount::set_tracking))
        .route("/move-axis", post(api::mount::move_axis))
        .route("/pulse-guide", post(api::mount::pulse_guide))
        .route("/tracking-rate", post(api::mount::tracking_rate))
        .route("/guide-rates", post(api::mount::guide_rates))
        .route("/site-sync", post(api::mount::site_sync))
}

fn focuser_routes() -> Router<AppState> {
    Router::new()
        .route("/", get(api::focuser::descriptor))
        .route("/move", post(api::focuser::move_relative))
        .route("/moveto", post(api::focuser::move_absolute))
        .route("/position", get(api::focuser::get_position))
        .route("/abort", post(api::focuser::abort))
        .route("/tempcomp", post(api::focuser::set_tempcomp))
        .route("/sync", post(api::focuser::sync))
        .route("/set-position", post(api::focuser::set_position))
}

fn filter_wheel_routes() -> Router<AppState> {
    Router::new()
        .route("/", get(api::filter_wheel::descriptor))
        .route("/change", post(api::filter_wheel::change))
        .route("/abort", post(api::filter_wheel::abort))
        .route("/import-seed", post(api::filter_wheel::import_seed))
}

fn guider_routes() -> Router<AppState> {
    Router::new()
        .route("/", get(api::guider::descriptor))
        .route("/start", post(api::guider::start))
        .route("/stop", post(api::guider::stop))
        .route("/pause", post(api::guider::pause))
        .route("/resume", post(api::guider::resume))
        .route("/dither", post(api::guider::dither))
}

fn equipment_routes() -> Router<AppState> {
    Router::new()
        .route("/estop", post(api::equipment::estop))
        .route("/resume-blocks", get(api::equipment::resume_blocks))
        .route(
            "/resume-blocks/clear",
            post(api::equipment::clear_resume_block),
        )
        .route("/events", get(api::equipment::events))
}

fn focus_routes() -> Router<AppState> {
    Router::new()
        .route("/run", post(api::focus::start_focus_run))
        .route("/abort", post(api::focus::abort_focus_run))
        .route("/status", get(api::focus::get_focus_status))
        .route("/history", get(api::focus::get_focus_history))
        .route("/drift", get(api::focus::get_drift_prediction))
        .route("/drift/history", get(api::focus::get_drift_history))
}

fn platesolve_routes() -> Router<AppState> {
    Router::new()
        .route("/status", get(api::plate_solve::status))
        .route("/solve", post(api::plate_solve::solve_frame))
}

/// WebSocket handler for telemetry — now sends real hardware state
async fn telemetry_ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_telemetry_socket(socket, state))
}

async fn handle_telemetry_socket(mut socket: WebSocket, state: AppState) {
    info!("Telemetry stream started");
    let mut ticker = interval(Duration::from_millis(1000));
    let mut vision_rx = state.vision_updates.subscribe();
    let mut focus_rx = state.focus_runs.subscribe();
    let mut device_rx = state.device_updates.subscribe();
    let mut equipment_rx = {
        use crate::equipment::traits::EquipmentReader;
        state.equipment.subscribe()
    };

    if send_focus_snapshot(&mut socket, &state).await.is_err() {
        return;
    }

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let telemetry_str = crate::telemetry::telemetry_event(&state).to_string();

                if let Err(e) = socket.send(Message::Text(telemetry_str)).await {
                    info!("Telemetry socket closed: {}", e);
                    break;
                }
            }
            device_result = device_rx.recv() => {
                if matches!(device_result, Err(tokio::sync::broadcast::error::RecvError::Closed)) { break; }
                let event=crate::telemetry::telemetry_event(&state).to_string();
                if socket.send(Message::Text(event)).await.is_err() { break; }
            }
            equipment_result = equipment_rx.recv() => {
                match equipment_result {
                    Ok(event) => {
                        let message = crate::telemetry::equipment_event_message(&event).to_string();
                        if socket.send(Message::Text(message)).await.is_err() { break; }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::debug!("Telemetry socket skipped {skipped} equipment events");
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            vision_result = vision_rx.recv() => {
                match vision_result {
                    Ok(observation) => {
                        let event = serde_json::json!({
                            "type": "VISION_UPDATE",
                            "observation": observation,
                        });
                        if let Err(e) = socket.send(Message::Text(event.to_string())).await {
                            info!("Telemetry socket closed: {}", e);
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::debug!("Telemetry socket skipped {skipped} vision updates");
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            focus_result = focus_rx.recv() => {
                match focus_result {
                    Ok(event) => {
                        if let Ok(message) = serde_json::to_string(event.as_ref()) {
                            if socket.send(Message::Text(message)).await.is_err() { break; }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::debug!(skipped, "Refreshing lagged autofocus telemetry");
                        if send_focus_snapshot(&mut socket, &state).await.is_err() { break; }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
}

async fn send_focus_snapshot(socket: &mut WebSocket, state: &AppState) -> Result<(), axum::Error> {
    let run = state.focus_runs.current();
    if !run.run_id.is_empty() {
        let event = crate::api::websocket::WsEvent::focus_snapshot((*run).clone());
        if let Ok(message) = serde_json::to_string(&event) {
            socket.send(Message::Text(message)).await?;
        }
    }
    Ok(())
}

/// WebSocket handler for live view streaming — sends real frame data
async fn camera_stream_ws(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_stream_socket(socket, state))
}

async fn handle_stream_socket(mut socket: WebSocket, state: AppState) {
    info!("Live view stream started");
    // Poll the latest slot at up to 60 Hz, sending each source frame once.
    // Native USB/camera latency determines the actual delivery rate.
    let mut ticker = interval(Duration::from_micros(16_667));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut cursor = preview::PreviewCursor::default();

    loop {
        tokio::select! {
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                _ => continue,
            },
            _ = ticker.tick() => {},
        }

        let runtime = state.camera_runtime.read().unwrap().clone();
        let generation = state.current_camera_generation();
        let available = runtime.connection_id.is_some() && runtime.streaming;
        // Duplicate ticks do not copy image buffers or re-encode the same image.
        let (update, frame) = {
            let latest = state.latest_frame.lock().unwrap();
            let update = cursor.next(latest.as_ref(), generation, available);
            let frame = if update == preview::PreviewUpdate::Frame {
                latest.clone()
            } else {
                None
            };
            (update, frame)
        };
        if update == preview::PreviewUpdate::Unchanged {
            continue;
        }

        let packet = if let Some(frame) = frame {
            let width = frame.width;
            let height = frame.height;
            let timestamp_ms = (frame.unix_timestamp * 1000.0) as u64;
            let jpeg = tokio::task::spawn_blocking(move || api::camera::encode_frame_jpeg(&frame))
                .await
                .ok()
                .flatten();
            // A disconnect/reconnect may have happened during JPEG encoding.
            let current = state.camera_runtime.read().unwrap().clone();
            if state.current_camera_generation() != generation
                || current.connection_id != runtime.connection_id
                || !current.streaming
            {
                cursor.next(None, state.current_camera_generation(), false);
                vec![0u8; 20]
            } else if let Some(jpeg) = jpeg {
                // [width:u32][height:u32][timestamp_ms:u64][format:u32=1][JPEG]
                let mut packet = Vec::with_capacity(20 + jpeg.len());
                packet.extend_from_slice(&(width as u32).to_le_bytes());
                packet.extend_from_slice(&(height as u32).to_le_bytes());
                packet.extend_from_slice(&timestamp_ms.to_le_bytes());
                packet.extend_from_slice(&1u32.to_le_bytes());
                packet.extend_from_slice(&jpeg);
                packet
            } else {
                vec![0u8; 20]
            }
        } else {
            // One empty packet actively clears a retired/absent camera image.
            vec![0u8; 20]
        };

        // Slow consumers receive latest frames, never an unbounded image queue.
        if !matches!(
            tokio::time::timeout(Duration::from_secs(2), socket.send(Message::Binary(packet))).await,
            Ok(Ok(()))
        ) {
            break;
        }
    }
    info!("Live view stream ended");
}
