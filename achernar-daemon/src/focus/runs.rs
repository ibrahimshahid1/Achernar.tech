//! Focus run snapshots for direct and relay observers. A reader never acquires a hardware permit.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, MutexGuard,
};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use uuid::Uuid;

use crate::api::websocket::WsEvent;

use super::classical_focus_solver::CurveFitResult;
use super::focus_agent::{
    hfr_source_counts, FocusRunState, FocusSample, HfrSource, HfrSourceCounts,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RejectedFocusSample {
    pub position: i32,
    pub timestamp: DateTime<Utc>,
    pub frame_id: Option<String>,
    pub hfr: Option<f64>,
    pub star_count: u32,
    pub reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FocusRunDetails {
    pub rig_id: Option<String>,
    pub camera_name: Option<String>,
    pub camera_driver: Option<String>,
    pub filter_name: Option<String>,
    pub filter_verified: bool,
    pub hfr_source: HfrSource,
    pub start_position: Option<i32>,
    pub sweep_positions: Vec<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusRunResponse {
    pub revision: u64,
    pub run_id: String,
    pub state: String,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
    #[serde(flatten)]
    pub details: FocusRunDetails,
    pub best_position: Option<i32>,
    pub best_hfr: Option<f64>,
    pub samples_count: u32,
    pub samples: Vec<FocusSample>,
    pub rejected_samples: Vec<RejectedFocusSample>,
    pub fit: Option<CurveFitResult>,
    pub failure_reason: Option<String>,
    pub abort_requested: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hfr_source_counts: Option<HfrSourceCounts>,
}

impl Default for FocusRunResponse {
    fn default() -> Self {
        Self {
            revision: 0,
            run_id: String::new(),
            state: FocusRunState::Idle.as_str().into(),
            started_at: None,
            finished_at: None,
            details: FocusRunDetails::default(),
            best_position: None,
            best_hfr: None,
            samples_count: 0,
            samples: Vec::new(),
            rejected_samples: Vec::new(),
            fit: None,
            failure_reason: None,
            abort_requested: false,
            verified: None,
            warnings: Vec::new(),
            hfr_source_counts: None,
        }
    }
}

#[derive(Default)]
struct Snapshots {
    current: Arc<FocusRunResponse>,
    history: Vec<Arc<FocusRunResponse>>,
    sealed: Option<bool>,
}

pub struct FocusRuns {
    /// Orders Start, explicit Abort and the terminal outcome decision.
    pub(crate) admission: Mutex<()>,
    snapshots: Mutex<Snapshots>,
    updates: broadcast::Sender<Arc<WsEvent>>,
}

impl Default for FocusRuns {
    fn default() -> Self {
        let (updates, _) = broadcast::channel(128);
        Self {
            admission: Mutex::new(()),
            snapshots: Mutex::new(Snapshots::default()),
            updates,
        }
    }
}

impl FocusRuns {
    fn lock(&self) -> MutexGuard<'_, Snapshots> {
        self.snapshots.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn current(&self) -> Arc<FocusRunResponse> {
        self.lock().current.clone()
    }

    pub fn history(&self) -> Vec<Arc<FocusRunResponse>> {
        self.lock().history.clone()
    }

    pub fn snapshot(&self) -> (Arc<FocusRunResponse>, Vec<Arc<FocusRunResponse>>) {
        let snapshots = self.lock();
        (snapshots.current.clone(), snapshots.history.clone())
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Arc<WsEvent>> {
        self.updates.subscribe()
    }

    pub(crate) fn begin(&self, id: Uuid, method: &str, abort: &AtomicBool) {
        let mut snapshots = self.lock();
        abort.store(false, Ordering::SeqCst);
        snapshots.sealed = None;
        let run = FocusRunResponse {
            revision: snapshots.current.revision + 1,
            run_id: id.to_string(),
            state: FocusRunState::Initializing.as_str().into(),
            started_at: Some(Utc::now()),
            ..FocusRunResponse::default()
        };
        self.send(&mut snapshots, run, Publication::Started(method.into()));
    }

    pub(crate) fn configure(&self, id: Uuid, details: FocusRunDetails) {
        self.update(id, Publication::Changed, |run| {
            run.hfr_source_counts = hfr_source_counts(details.hfr_source, &run.samples);
            run.details = details;
        });
    }

    pub(crate) fn transition(&self, id: Uuid, state: FocusRunState) {
        self.update(id, Publication::Changed, |run| {
            run.state = state.as_str().into()
        });
    }

    pub(crate) fn fit(&self, id: Uuid, fit: &CurveFitResult, best_position: i32) {
        self.update(id, Publication::Changed, |run| {
            run.best_position = Some(best_position);
            run.best_hfr = Some(fit.predicted_hfr);
            run.fit = Some(fit.clone());
        });
    }

    pub(crate) fn sample(&self, id: Uuid, sample: &FocusSample) {
        self.update(id, Publication::Sample, |run| {
            run.samples.push(sample.clone());
            run.samples_count = run.samples.len() as u32;
            run.hfr_source_counts = hfr_source_counts(run.details.hfr_source, &run.samples);
        });
    }

    pub(crate) fn reject(&self, id: Uuid, sample: RejectedFocusSample) {
        self.update(id, Publication::Changed, |run| {
            run.rejected_samples.push(sample)
        });
    }

    /// Caller holds admission. A late Abort cannot reverse an outcome already decided.
    pub(crate) fn request_abort(&self, abort: &AtomicBool) {
        let mut snapshots = self.lock();
        if snapshots.sealed.is_some()
            || snapshots.current.finished_at.is_some()
            || snapshots.current.run_id.is_empty()
        {
            return;
        }
        abort.store(true, Ordering::SeqCst);
        if !snapshots.current.abort_requested {
            let mut run = (*snapshots.current).clone();
            run.revision += 1;
            run.abort_requested = true;
            self.send(&mut snapshots, run, Publication::Changed);
        }
    }

    /// Stop accepting Abort for this run once its last hardware step has settled.
    /// Caller holds admission and uses the returned cancellation state for the audit outcome.
    pub(crate) fn seal(&self, id: Uuid, abort: &AtomicBool) -> bool {
        let mut snapshots = self.lock();
        if snapshots.current.run_id == id.to_string() {
            *snapshots
                .sealed
                .get_or_insert_with(|| abort.load(Ordering::SeqCst))
        } else {
            false
        }
    }

    pub(crate) fn finish(
        &self,
        id: Uuid,
        state: FocusRunState,
        verified: Option<bool>,
        warnings: Vec<String>,
        failure_reason: Option<String>,
    ) {
        self.update(id, Publication::Finished, |run| {
            run.state = state.as_str().into();
            run.finished_at = Some(Utc::now());
            run.verified = verified;
            run.warnings = warnings;
            run.failure_reason = failure_reason;
            if state == FocusRunState::Aborted {
                run.abort_requested = true;
            }
        });
    }

    fn update(
        &self,
        id: Uuid,
        publication: Publication,
        change: impl FnOnce(&mut FocusRunResponse),
    ) {
        let mut snapshots = self.lock();
        if snapshots.current.run_id != id.to_string() || snapshots.current.finished_at.is_some() {
            return;
        }
        let mut run = (*snapshots.current).clone();
        run.revision += 1;
        change(&mut run);
        self.send(&mut snapshots, run, publication);
    }

    fn send(&self, snapshots: &mut Snapshots, run: FocusRunResponse, publication: Publication) {
        let old_state = snapshots.current.state.clone();
        snapshots.current = Arc::new(run);
        if snapshots.current.finished_at.is_some() {
            snapshots.history.push(snapshots.current.clone());
        }
        if self.updates.receiver_count() != 0 {
            let event = publication.event((*snapshots.current).clone(), old_state);
            let _ = self.updates.send(Arc::new(event));
        }
    }
}

enum Publication {
    Started(String),
    Changed,
    Sample,
    Finished,
}

impl Publication {
    fn event(self, run: FocusRunResponse, old_state: String) -> WsEvent {
        let run_id = run.run_id.clone();
        match self {
            Self::Started(method) => WsEvent::FocusRunStarted {
                run_id,
                method,
                run,
            },
            Self::Sample => {
                let sample_index = run.samples.len() - 1;
                let sample = &run.samples[sample_index];
                WsEvent::FocusSampleCaptured {
                    run_id,
                    position: sample.position,
                    hfr: sample.hfr,
                    star_count: sample.star_count,
                    sample_index,
                    run,
                }
            }
            Self::Finished if run.state == FocusRunState::Failed.as_str() => {
                WsEvent::FocusRunFailed {
                    run_id,
                    error: run
                        .failure_reason
                        .clone()
                        .unwrap_or_else(|| "Autofocus failed".into()),
                    run,
                }
            }
            Self::Finished
                if run.state == FocusRunState::Converged.as_str()
                    && run.best_position.is_some()
                    && run.best_hfr.is_some() =>
            {
                WsEvent::FocusRunConverged {
                    run_id,
                    best_position: run.best_position.unwrap(),
                    best_hfr: run.best_hfr.unwrap(),
                    run,
                }
            }
            _ => WsEvent::FocusRunStateChanged {
                run_id,
                old_state,
                new_state: run.state.clone(),
                run,
            },
        }
    }
}
