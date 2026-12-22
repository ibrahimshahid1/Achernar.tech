//! Direct, read-only view of the current daemon's capture archive.

use axum::{
    extract::{rejection::QueryRejection, Path, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::{
    api::api_error::ApiError,
    state::AppState,
    storage::library_repo::{self as repo, Cursor},
};

#[cfg(test)]
mod tests;
mod thumbnail;

static THUMBNAIL_WORKERS: Semaphore = Semaphore::const_new(2);
const DEFAULT_LIMIT: u16 = 50;
const MAX_LIMIT: u16 = 100;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/capabilities", get(capabilities))
        .route("/sessions", get(sessions))
        .route("/frames", get(frames))
        .route("/frames/:frame_id/assets", get(assets))
        .route("/frames/:frame_id/thumbnail", get(frame_thumbnail))
}

async fn capabilities() -> impl IntoResponse {
    Json(serde_json::json!({
        "schema_version": 1,
        "read_only": true,
        "sessions": true,
        "frames": true,
        "assets": true,
        "thumbnails": true,
        "review_persistence": false,
        "session_lifecycle": false,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PageQuery {
    limit: Option<u16>,
    cursor: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FramesQuery {
    limit: Option<u16>,
    cursor: Option<String>,
    scope: Option<FrameScope>,
    session_id: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum FrameScope {
    #[default]
    All,
    Unassigned,
    Session,
}

struct Paging {
    limit: usize,
    after: Option<Cursor>,
}

impl Paging {
    fn new(limit: Option<u16>, cursor: Option<String>) -> Result<Self, ApiError> {
        let limit = limit.unwrap_or(DEFAULT_LIMIT);
        if !(1..=MAX_LIMIT).contains(&limit) {
            return Err(invalid_query("limit must be between 1 and 100"));
        }
        let after = cursor.as_deref().map(decode_cursor).transpose()?;
        Ok(Self {
            limit: usize::from(limit),
            after,
        })
    }

    fn query_limit(&self) -> i64 {
        self.limit as i64 + 1
    }

    fn page<T>(&self, mut items: Vec<T>, key: impl Fn(&T) -> (&str, &str)) -> Json<Page<T>> {
        let next_cursor = if items.len() > self.limit {
            items.truncate(self.limit);
            items.last().and_then(|item| {
                let (timestamp, id) = key(item);
                serde_json::to_vec(&(timestamp, id))
                    .ok()
                    .map(|value| URL_SAFE_NO_PAD.encode(value))
            })
        } else {
            None
        };
        Json(Page { items, next_cursor })
    }
}

#[derive(Serialize)]
struct Page<T> {
    items: Vec<T>,
    next_cursor: Option<String>,
}

fn decode_cursor(encoded: &str) -> Result<Cursor, ApiError> {
    if encoded.len() <= 2048 {
        if let Some(Cursor(timestamp, id)) = URL_SAFE_NO_PAD
            .decode(encoded)
            .ok()
            .and_then(|value| serde_json::from_slice(&value).ok())
            .filter(|Cursor(timestamp, id)| (1..=128).contains(&timestamp.len()) && valid_id(id))
        {
            return Ok(Cursor(timestamp, id));
        }
    }
    Err(invalid_query("Invalid Library cursor"))
}

fn valid_id(id: &str) -> bool {
    (1..=512).contains(&id.len()) && !id.contains(char::is_control)
}

fn invalid_query(message: &'static str) -> ApiError {
    ApiError::new(StatusCode::BAD_REQUEST, "library_invalid_query", message)
}

fn read_query<T>(query: Result<Query<T>, QueryRejection>) -> Result<T, ApiError> {
    query
        .map(|Query(value)| value)
        .map_err(|_| invalid_query("Invalid Library query"))
}

fn unavailable(error: sqlx::Error) -> ApiError {
    tracing::warn!(%error, "Could not read the capture catalogue");
    ApiError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "library_unavailable",
        "The capture catalogue could not be read",
    )
}

async fn sessions(
    State(state): State<AppState>,
    query: Result<Query<PageQuery>, QueryRejection>,
) -> Result<Json<Page<repo::Session>>, ApiError> {
    let PageQuery { limit, cursor } = read_query(query)?;
    let paging = Paging::new(limit, cursor)?;
    let items = repo::sessions(
        state.local_store.pool(),
        paging.after.as_ref(),
        paging.query_limit(),
    )
    .await
    .map_err(unavailable)?;
    Ok(paging.page(items, |item| (&item.started_at, &item.id)))
}

async fn frames(
    State(state): State<AppState>,
    query: Result<Query<FramesQuery>, QueryRejection>,
) -> Result<Json<Page<repo::Frame>>, ApiError> {
    let FramesQuery {
        limit,
        cursor,
        scope,
        session_id,
    } = read_query(query)?;
    let paging = Paging::new(limit, cursor)?;
    let db = state.local_store.pool();
    let scope = match (scope.unwrap_or_default(), session_id.as_deref()) {
        (FrameScope::All, None) => repo::Scope::All,
        (FrameScope::Unassigned, None) => repo::Scope::Unassigned,
        (FrameScope::Session, Some(id)) if valid_id(id) => {
            if !repo::session_exists(db, id).await.map_err(unavailable)? {
                return Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    "library_session_not_found",
                    "No such session in the capture catalogue",
                ));
            }
            repo::Scope::Session(id)
        }
        _ => {
            return Err(invalid_query(
                "A session id is required only for the session scope",
            ))
        }
    };
    let items = repo::frames(db, scope, paging.after.as_ref(), paging.query_limit())
        .await
        .map_err(unavailable)?;
    Ok(paging.page(items, |item| (&item.captured_at, &item.id)))
}

async fn require_frame(state: &AppState, frame_id: &str) -> Result<(), ApiError> {
    if !valid_id(frame_id) {
        return Err(invalid_query("Invalid Library frame id"));
    }
    if !repo::frame_exists(state.local_store.pool(), frame_id)
        .await
        .map_err(unavailable)?
    {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "library_frame_not_found",
            "No such committed capture in the catalogue",
        ));
    }
    Ok(())
}

async fn assets(
    State(state): State<AppState>,
    Path(frame_id): Path<String>,
    query: Result<Query<PageQuery>, QueryRejection>,
) -> Result<Json<Page<repo::Asset>>, ApiError> {
    let PageQuery { limit, cursor } = read_query(query)?;
    let paging = Paging::new(limit, cursor)?;
    require_frame(&state, &frame_id).await?;
    let items = repo::assets(
        state.local_store.pool(),
        &frame_id,
        paging.after.as_ref(),
        paging.query_limit(),
    )
    .await
    .map_err(unavailable)?;
    Ok(paging.page(items, |item| (&item.created_at, &item.id)))
}

async fn frame_thumbnail(
    State(state): State<AppState>,
    Path(frame_id): Path<String>,
) -> Result<Response, ApiError> {
    require_frame(&state, &frame_id).await?;
    let sources = repo::thumbnail_sources(state.local_store.pool(), &frame_id)
        .await
        .map_err(unavailable)?;
    if sources.is_empty() {
        return Err(thumbnail_unavailable());
    }
    let permit = THUMBNAIL_WORKERS.try_acquire().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "library_thumbnail_busy",
            "The daemon is preparing other thumbnails. Try again shortly.",
        )
    })?;
    let root = state.capture_store.root().to_path_buf();
    let jpeg = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        thumbnail::render(&root, &sources)
    })
    .await
    .map_err(|error| {
        tracing::warn!(%error, "Library thumbnail worker failed");
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "library_unavailable",
            "The thumbnail could not be prepared",
        )
    })?
    .ok_or_else(thumbnail_unavailable)?;
    Ok((
        [
            (header::CONTENT_TYPE, "image/jpeg"),
            (header::CACHE_CONTROL, "private, no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        jpeg,
    )
        .into_response())
}

fn thumbnail_unavailable() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "library_thumbnail_unavailable",
        "This capture has no readable thumbnail source",
    )
}
