//! Reserve a request before waiting for acquisition. Only this short bookkeeping
//! section is serialized; lookups never take a camera or acquisition lock.
use super::{ApiError, AppState, CameraActivity, CaptureParams, ImageData};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;

#[derive(Default)]
pub struct Captures {
    active: Vec<Entry>,
    recent: VecDeque<Entry>,
}

#[derive(Clone, Serialize)]
struct Entry {
    capture_id: String,
    client_request_id: Option<String>,
    status: &'static str,
    frame_id: Option<String>,
    error: Option<String>,
    error_code: Option<&'static str>,
    result: Option<ImageData>,
}

#[derive(Default, Deserialize)]
pub struct Lookup {
    client_request_id: Option<String>,
    capture_id: Option<String>,
}

fn invalid_id() -> ApiError {
    ApiError::new(
        StatusCode::BAD_REQUEST,
        "invalid_client_request_id",
        "Use 1–64 letters, digits, hyphens or underscores for client_request_id.",
    )
}

fn validate(id: &str) -> Result<(), ApiError> {
    if !(1..=64).contains(&id.len())
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(invalid_id());
    }
    Ok(())
}

pub fn parse_request(body: Value) -> Result<CaptureParams, ApiError> {
    if let Some(id) = body.get("client_request_id") {
        validate(id.as_str().ok_or_else(invalid_id)?)?;
    }
    serde_json::from_value(body)
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, "invalid_capture", e.to_string()))
}

async fn find(
    state: &AppState,
    captures: &Captures,
    query: &Lookup,
) -> Result<Option<Entry>, ApiError> {
    let by_request = match (&query.client_request_id, &query.capture_id) {
        (Some(id), None) => {
            validate(id)?;
            true
        }
        (None, Some(id)) if !id.is_empty() => false,
        _ => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "invalid_capture_lookup",
                "Supply either client_request_id or capture_id.",
            ))
        }
    };
    let matches = |entry: &&Entry| {
        if by_request {
            entry.client_request_id == query.client_request_id
        } else {
            Some(&entry.capture_id) == query.capture_id.as_ref()
        }
    };
    if let Some(entry) = captures
        .active
        .iter()
        .chain(captures.recent.iter().rev())
        .find(matches)
    {
        let mut snapshot = entry.clone();
        let runtime = state.camera_runtime.read().unwrap();
        if snapshot.status == "queued" && runtime.operation_id.as_ref() == Some(&entry.capture_id) {
            snapshot.status = if runtime.activity == CameraActivity::Exposing {
                "exposing"
            } else {
                "processing"
            };
        }
        return Ok(Some(snapshot));
    }
    let row: Option<(String,Option<String>,String,Option<String>,Option<String>,Option<String>)> = sqlx::query_as(
        "SELECT capture_id, json_extract(requested_json, '$.client_request_id'), status, frame_id, error, result_json
         FROM capture_attempts WHERE rig_id = ? AND
         (capture_id = ? OR json_extract(requested_json, '$.client_request_id') = ?)
         ORDER BY rowid DESC LIMIT 1")
        .bind(&state.rig_id).bind(&query.capture_id).bind(&query.client_request_id)
        .fetch_optional(state.local_store.pool()).await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR,"capture_lookup_failed",e.to_string()))?;
    Ok(row.map(
        |(capture_id, client_request_id, status, frame_id, error, reply)| Entry {
            capture_id,
            client_request_id,
            frame_id,
            error,
            status: match status.as_str() {
                "committed" => "committed",
                "started" => "processing",
                _ => "failed",
            },
            error_code: None,
            result: reply.and_then(|json| {
                serde_json::from_str(&json)
                    .map_err(|e| tracing::warn!("Cannot decode capture reply: {e}"))
                    .ok()
            }),
        },
    ))
}

pub async fn reserve(
    state: &AppState,
    capture_id: &str,
    params: &CaptureParams,
) -> Result<Option<ImageData>, ApiError> {
    let mut captures = state.captures.lock().await;
    if let Some(id) = &params.client_request_id {
        let query = Lookup {
            client_request_id: Some(id.clone()),
            capture_id: None,
        };
        if let Some(entry) = find(state, &captures, &query).await? {
            if entry.status != "failed" {
                if let Some(image) = entry.result {
                    return Ok(Some(image));
                }
                let mut err = ApiError::new(
                    StatusCode::CONFLICT,
                    "capture_duplicate_request",
                    format!(
                        "Capture {} already accepted. Check its result before retrying.",
                        entry.capture_id
                    ),
                );
                err.capture_id = Some(entry.capture_id);
                return Err(err);
            }
        }
    }
    captures.active.push(Entry {
        client_request_id: params.client_request_id.clone(),
        capture_id: capture_id.into(),
        status: "queued",
        frame_id: None,
        error: None,
        error_code: None,
        result: None,
    });
    Ok(None)
}

pub async fn finish(state: &AppState, id: &str, outcome: &Result<ImageData, ApiError>) {
    let mut captures = state.captures.lock().await;
    let index = captures
        .active
        .iter()
        .position(|e| e.capture_id == id)
        .expect("reserved capture");
    let mut entry = captures.active.swap_remove(index);
    match outcome {
        Ok(image) => {
            entry.status = "committed";
            entry.frame_id = Some(image.id.clone());
            entry.result = Some(image.clone());
            // The archive commit is authoritative even if caching its reply fails.
            if let Err(e) = sqlx::query("UPDATE capture_attempts SET result_json = ? WHERE capture_id = ? AND status = 'committed'")
                .bind(sqlx::types::Json(image)).bind(id).execute(state.local_store.pool()).await {
                tracing::warn!("Capture {id} committed, could not save reply: {e}");
            }
        }
        Err(error) => {
            entry.status = "failed";
            entry.error = Some(error.message.clone());
            entry.error_code = Some(error.code);
        }
    }
    captures.recent.push_back(entry);
    if captures.recent.len() > 64 {
        captures.recent.pop_front();
    }
}

pub async fn lookup_value(state: &AppState, query: Lookup) -> Result<Value, ApiError> {
    let captures = state.captures.lock().await;
    let entry = find(state, &captures, &query).await?.ok_or_else(|| {
        ApiError::new(
            StatusCode::NOT_FOUND,
            "capture_not_found",
            "No matching capture.",
        )
    })?;
    Ok(serde_json::json!(entry))
}

pub async fn lookup(
    State(state): State<AppState>,
    Query(query): Query<Lookup>,
) -> Result<Json<Value>, ApiError> {
    lookup_value(&state, query).await.map(Json)
}
