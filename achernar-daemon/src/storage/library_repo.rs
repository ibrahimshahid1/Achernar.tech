//! Read-only catalogue queries for the committed capture archive.

use serde::{Deserialize, Serialize};
use sqlx::{FromRow, SqlitePool};

// Analysis-only samples written directly by FrameStore also default to
// `committed`, but have no capture id and are not exposure archive entries.
const COMMITTED: &str = "f.capture_status = 'committed' AND f.capture_id IS NOT NULL";
const THUMBNAIL_SOURCE: &str =
    "((a.role = 'thumbnail' AND a.media_type IN ('image/jpeg', 'image/png'))
    OR (a.role = 'camera_jpeg' AND a.media_type = 'image/jpeg')
    OR (a.role = 'analysis_luma' AND a.media_type = 'image/png')
    OR (a.role = 'sensor_fits' AND a.media_type = 'application/fits'))";

#[derive(Serialize, Deserialize)]
pub(crate) struct Cursor(pub String, pub String);

#[derive(Serialize, FromRow)]
pub(crate) struct Session {
    pub id: String,
    pub started_at: String,
    name: Option<String>,
    rig_id: Option<String>,
    target_name: Option<String>,
    ended_at: Option<String>,
    status: String,
    frame_count: i64,
}

pub(crate) async fn sessions(
    db: &SqlitePool,
    after: Option<&Cursor>,
    limit: i64,
) -> Result<Vec<Session>, sqlx::Error> {
    // Older rows can use SQLite's datetime('now') form. Normalize those UTC
    // times so they sort and display consistently alongside RFC 3339 rows.
    let query = format!(
        "WITH summary AS (
           SELECT s.id, s.name, s.rig_id, s.target_name, s.status,
                  COALESCE(strftime('%Y-%m-%dT%H:%M:%fZ', s.started_at), s.started_at) AS started_at,
                  COALESCE(strftime('%Y-%m-%dT%H:%M:%fZ', s.ended_at), s.ended_at) AS ended_at,
                  (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.id AND {COMMITTED}) AS frame_count
           FROM sessions s
         )
         SELECT * FROM summary
         WHERE ? IS NULL OR (started_at, id) < (?, ?)
         ORDER BY started_at DESC, id DESC LIMIT ?"
    );
    sqlx::query_as(&query)
        .bind(after.map(|key| &key.0))
        .bind(after.map(|key| &key.0))
        .bind(after.map(|key| &key.1))
        .bind(limit)
        .fetch_all(db)
        .await
}

pub(crate) async fn session_exists(db: &SqlitePool, id: &str) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?)")
        .bind(id)
        .fetch_one(db)
        .await
}

pub(crate) enum Scope<'a> {
    All,
    Unassigned,
    Session(&'a str),
}

#[derive(Serialize, FromRow)]
pub(crate) struct Frame {
    pub id: String,
    pub captured_at: String,
    capture_id: String,
    session_id: Option<String>,
    session_available: bool,
    rig_id: Option<String>,
    night_id: Option<String>,
    camera_name: Option<String>,
    capture_type: String,
    width: Option<i64>,
    height: Option<i64>,
    exposure_s: Option<f64>,
    iso: Option<f64>,
    gain: Option<f64>,
    filter_name: Option<String>,
    temperature: Option<f64>,
    hfr: Option<f64>,
    fwhm: Option<f64>,
    star_count: Option<i64>,
    thumbnail_available: bool,
}

pub(crate) async fn frames(
    db: &SqlitePool,
    scope: Scope<'_>,
    after: Option<&Cursor>,
    limit: i64,
) -> Result<Vec<Frame>, sqlx::Error> {
    let (unassigned, session) = match scope {
        Scope::All => (false, None),
        Scope::Unassigned => (true, None),
        Scope::Session(id) => (false, Some(id)),
    };
    let query = format!(
        "SELECT f.id, f.captured_at, f.capture_id, f.session_id, s.id IS NOT NULL AS session_available,
                f.rig_id, f.night_id, f.camera_name, f.capture_type, f.width, f.height,
                f.exposure_s, f.iso, f.gain, f.filter_name, f.temperature,
                CASE WHEN typeof(json_extract(q, '$.hfr')) IN ('integer', 'real')
                     THEN CAST(json_extract(q, '$.hfr') AS REAL) END AS hfr,
                CASE WHEN typeof(json_extract(q, '$.fwhm')) IN ('integer', 'real')
                     THEN CAST(json_extract(q, '$.fwhm') AS REAL) END AS fwhm,
                CASE WHEN typeof(json_extract(q, '$.star_count')) = 'integer'
                     THEN json_extract(q, '$.star_count') END AS star_count,
                EXISTS(SELECT 1 FROM frame_assets a WHERE a.frame_id = f.id AND {THUMBNAIL_SOURCE})
                  AS thumbnail_available
         FROM (SELECT *, CASE WHEN json_valid(quality_json) THEN quality_json ELSE '{{}}' END AS q FROM frames) f
         LEFT JOIN sessions s ON s.id = f.session_id
         WHERE {COMMITTED}
           AND (NOT ? OR s.id IS NULL) AND (? IS NULL OR s.id = ?)
           AND (? IS NULL OR (f.captured_at, f.id) < (?, ?))
         ORDER BY f.captured_at DESC, f.id DESC LIMIT ?"
    );
    sqlx::query_as(&query)
        .bind(unassigned)
        .bind(session)
        .bind(session)
        .bind(after.map(|key| &key.0))
        .bind(after.map(|key| &key.0))
        .bind(after.map(|key| &key.1))
        .bind(limit)
        .fetch_all(db)
        .await
}

pub(crate) async fn frame_exists(db: &SqlitePool, id: &str) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar(&format!(
        "SELECT EXISTS(SELECT 1 FROM frames f WHERE f.id = ? AND {COMMITTED})"
    ))
    .bind(id)
    .fetch_one(db)
    .await
}

#[derive(Serialize, FromRow)]
pub(crate) struct Asset {
    pub id: String,
    pub created_at: String,
    role: String,
    variant: i64,
    media_type: String,
    byte_length: i64,
    width: Option<i64>,
    height: Option<i64>,
    bit_depth: Option<i64>,
}

pub(crate) async fn assets(
    db: &SqlitePool,
    frame_id: &str,
    after: Option<&Cursor>,
    limit: i64,
) -> Result<Vec<Asset>, sqlx::Error> {
    let query = format!(
        "SELECT a.id, a.created_at, a.role, a.variant, a.media_type, a.byte_length,
                a.width, a.height, a.bit_depth
         FROM frame_assets a JOIN frames f ON f.id = a.frame_id
         WHERE f.id = ? AND {COMMITTED}
           AND (? IS NULL OR (a.created_at, a.id) < (?, ?))
         ORDER BY a.created_at DESC, a.id DESC LIMIT ?"
    );
    sqlx::query_as(&query)
        .bind(frame_id)
        .bind(after.map(|key| &key.0))
        .bind(after.map(|key| &key.0))
        .bind(after.map(|key| &key.1))
        .bind(limit)
        .fetch_all(db)
        .await
}

#[derive(FromRow)]
pub(crate) struct ThumbnailSource {
    pub relative_path: String,
    pub media_type: String,
    pub byte_length: i64,
    pub checksum_sha256: String,
}

pub(crate) async fn thumbnail_sources(
    db: &SqlitePool,
    frame_id: &str,
) -> Result<Vec<ThumbnailSource>, sqlx::Error> {
    // Prefer the first asset of each role. Bound the fallback work even if
    // a future capture pipeline stores many variants of a rendered image.
    let query = format!(
        "SELECT a.relative_path, a.media_type, a.byte_length, a.checksum_sha256
         FROM frame_assets a JOIN frames f ON f.id = a.frame_id
         WHERE f.id = ? AND {COMMITTED} AND {THUMBNAIL_SOURCE}
           AND a.variant = (SELECT MIN(variant) FROM frame_assets WHERE frame_id = f.id AND role = a.role)
         ORDER BY CASE a.role WHEN 'thumbnail' THEN 0 WHEN 'camera_jpeg' THEN 1
                              WHEN 'analysis_luma' THEN 2 ELSE 3 END LIMIT 4"
    );
    sqlx::query_as(&query).bind(frame_id).fetch_all(db).await
}
