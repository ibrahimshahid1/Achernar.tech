//! Offline replay of synthetic frame measurements through the real focus agent.
//! This test target has no camera, motor or focus-history persistence.

use super::focus_agent::{sweep_positions, FocusAgent, FocusSample};
use crate::config::FocusConfig;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    position: i32,
    hfr: f64,
    star_count: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sweep {
    id: String,
    start_position: i32,
    step_size: i32,
    samples: Vec<Measurement>,
}

async fn replay(sweep: &Sweep) -> Value {
    let config = FocusConfig {
        initial_step_size: sweep.step_size,
        ..FocusConfig::default()
    };
    let limits = &config.safety;
    assert!((1..=limits.max_step_single).contains(&sweep.step_size));
    assert!((limits.min_position..=limits.max_position).contains(&sweep.start_position));
    let positions = sweep_positions(&config, sweep.start_position);
    for sample in &sweep.samples {
        assert!(positions.contains(&sample.position), "off-grid sample");
        assert!(sample.star_count > 0 && sample.hfr.is_finite() && sample.hfr > 0.0);
    }
    let mut agent = FocusAgent::new();
    let mut fit = None;
    let result = agent
        .run_autofocus_with_id(
            uuid::Uuid::new_v4(),
            &config,
            "offline-synthetic".into(),
            None,
            sweep.start_position,
            |position| {
                // Missing measurements stay missing. The agent enforces its
                // distinct-position minimum after reducing repeated exposures.
                let samples = sweep
                    .samples
                    .iter()
                    .filter(|m| m.position == position)
                    .map(|m| FocusSample {
                        position,
                        hfr: m.hfr,
                        hfd: Some(2.0 * m.hfr),
                        fwhm: None,
                        star_count: m.star_count,
                        quality_score: None,
                        temperature: None,
                        timestamp: chrono::Utc::now(),
                        frame_id: None,
                        fit_hfr: None,
                    })
                    .collect();
                std::future::ready(Ok(samples))
            },
            |value| fit = value.cloned(),
        )
        .await;
    let run = agent.current_run().expect("focus run must be recorded");
    assert_eq!(run.samples.len(), sweep.samples.len());
    json!({
        "id": sweep.id,
        "status": if result.is_ok() { "converged" } else { "failed" },
        "reason": result.err().map(|e| e.to_string()),
        "best_position": run.best_position, "best_hfr": run.best_hfr, "fit": fit,
        "positions": positions, "samples": run.samples.len(),
        "config": {
            "initial_step_size": config.initial_step_size,
            "sweep_radius_points": config.sweep_radius_points,
            "min_confidence_to_act": limits.min_confidence_to_act,
            "max_total_travel_per_run": limits.max_total_travel_per_run,
            "max_step_single": limits.max_step_single,
            "min_position": limits.min_position, "max_position": limits.max_position,
        }
    })
}

#[tokio::test]
#[ignore = "offline focus replay using ACHERNAR_FOCUS_EVAL_MANIFEST and ACHERNAR_FOCUS_EVAL_OUT"]
async fn focus_eval_bridge() -> anyhow::Result<()> {
    let input = std::fs::File::open(std::env::var("ACHERNAR_FOCUS_EVAL_MANIFEST")?)?;
    let sweeps: Vec<Sweep> = serde_json::from_reader(std::io::BufReader::new(input))?;
    assert!(!sweeps.is_empty());
    let mut ids = HashSet::new();
    let mut rows = Vec::with_capacity(sweeps.len());
    for sweep in &sweeps {
        assert!(!sweep.id.is_empty() && ids.insert(&sweep.id));
        rows.push(replay(sweep).await);
    }
    let output = std::fs::File::create_new(std::env::var("ACHERNAR_FOCUS_EVAL_OUT")?)?;
    serde_json::to_writer(output, &rows)?;
    Ok(())
}

#[tokio::test]
async fn replay_uses_agent_medians_and_fails_with_four_positions() {
    let mut sweep = Sweep {
        id: "bracket".into(),
        start_position: 10000,
        step_size: 50,
        samples: vec![],
    };
    for index in -3i32..=3 {
        let hfr = 1.0 + f64::from(index.pow(2)) / 4.0;
        for reading in [hfr, 20.0, hfr] {
            sweep.samples.push(Measurement {
                position: 10000 + 50 * index,
                hfr: reading,
                star_count: 6,
            });
        }
    }
    let row = replay(&sweep).await;
    assert_eq!(row["best_position"], 10000);
    assert_eq!(row["samples"], 21);
    sweep.samples.truncate(12);
    let row = replay(&sweep).await;
    assert_eq!(row["status"], "failed");
    assert!(row["fit"].is_null() && row["best_position"].is_null());
    assert!(row["reason"].as_str().unwrap().contains("five distinct"));
}
