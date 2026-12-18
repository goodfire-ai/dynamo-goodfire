// SPDX-License-Identifier: Apache-2.0

//! Frontend probe monitoring (`--monitor-rules`): applies `goodfire-monitor`
//! rules and LLM judges on Dynamo's internal chat stream.

pub mod decisions;
mod judge;
pub mod rules;
pub mod stage;
#[cfg(test)]
mod tests;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use goodfire_monitor::{MonitorRegistry, SessionConfig, chat::OpenAiChat};
use serde_json::{Value, json};
use tracing::info;

pub use rules::{MonitorRules, Rule};
pub use stage::MonitoredChatEngine;

/// Pipeline context key carrying `extra_args.monitoring` from [`MonitoredChatEngine`]
/// into [`crate::preprocessor::OpenAIPreprocessor`].
pub const MONITORING_REQUEST_CONTEXT_KEY: &str = "goodfire.monitoring";

/// Client request field dropped when monitor rules are active so clients cannot
/// override the rule set's monitor selection.
pub const REQUESTED_MONITORS_FIELD: &str = "requested_monitors";

/// Error code returned for unmonitored model routes when `--monitor-rules` is set.
pub const ROUTE_NOT_MONITORED: &str = "route_not_monitored";

/// Shared frontend monitoring configuration built once at startup from
/// `--monitor-rules <file>`.
#[derive(Clone)]
pub struct MonitorState {
    registry: MonitorRegistry<OpenAiChat>,
    session_config: SessionConfig,
    expose_scores: bool,
    expose_decisions: bool,
    content_filter_message: Option<String>,
}

impl fmt::Debug for MonitorState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MonitorState")
            .field("monitors", &self.registry.names())
            .field("session_config", &self.session_config)
            .field("expose_scores", &self.expose_scores)
            .field("expose_decisions", &self.expose_decisions)
            .field(
                "content_filter_message",
                &self.content_filter_message.is_some(),
            )
            .field("rules_count", &self.registry.len())
            .finish()
    }
}

impl MonitorState {
    /// Load `--monitor-rules <path>`, resolve every judge's `api_key_env`, and
    /// construct the judge HTTP transports. Any error fails startup.
    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Arc<Self>> {
        let path = path.as_ref();
        let rules = rules::load(path).map_err(anyhow::Error::msg)?;
        let state = Self::from_rules(&rules)?;
        info!(
            path = %path.display(),
            rules = rules.rules.len(),
            judges = rules.judges().count(),
            monitors = ?state.monitors(),
            "Monitoring chat completions, responses, and messages"
        );
        for judge in rules.judges() {
            info!(
                monitor = judge.monitor,
                action = ?judge.action,
                threshold = ?judge.threshold,
                at = ?judge.at,
                blocking = judge.blocking,
                url = judge.url(),
                model = judge.model,
                on_error = ?judge.on_error,
                "LLM judge"
            );
        }
        Ok(state)
    }

    /// Build [`MonitorState`] from parsed [`MonitorRules`] over reqwest judge transports.
    pub fn from_rules(rules: &MonitorRules) -> anyhow::Result<Arc<Self>> {
        let registry = rules::registry(rules).map_err(anyhow::Error::msg)?;
        Ok(Self::with_registry(rules, registry))
    }

    /// Build [`MonitorState`] with an explicit registry (used in unit tests with fake judges).
    pub fn with_registry(rules: &MonitorRules, registry: MonitorRegistry<OpenAiChat>) -> Arc<Self> {
        Arc::new(Self {
            registry,
            session_config: rules.session.clone(),
            expose_scores: rules.expose_scores,
            expose_decisions: rules.expose_decisions,
            content_filter_message: rules.content_filter_message.clone(),
        })
    }

    /// The monitors requested from workers, in registration order.
    pub fn monitors(&self) -> Vec<String> {
        self.registry.names()
    }

    /// Payload injected into `PreprocessedRequest.extra_args.monitoring`.
    pub fn worker_monitoring_request(&self) -> Value {
        // OpenAiChat consumes events, including for expose_scores. Older
        // workers ignore events_only and send the full MMP payload.
        json!({
            "monitors": self.registry.names(),
            "return_probe_scores": false,
            "events_only": true,
        })
    }

    /// Refuse unsupported startup configurations when `--monitor-rules` is active:
    /// - Request migration (`migration_limit > 0`), because migrated requests lose
    ///   their worker-side `ChoiceMonitor` state.
    ///
    /// Disaggregated prefill/decode workers are supported (prefill hands off probe
    /// state and prompt events via `kv_transfer_params` / `MetadataBuffers`).
    pub fn validate_startup_constraints(migration_limit: u32) -> anyhow::Result<()> {
        if migration_limit > 0 {
            anyhow::bail!(
                "--monitor-rules cannot be combined with request migration \
                 (--migration-limit={migration_limit}): migrated requests lose monitor state"
            );
        }
        Ok(())
    }
}

/// 403 `route_not_monitored` response for model routes that do not pass through
/// Dynamo's monitored chat stream.
pub fn route_not_monitored_response(route: &str) -> Response {
    let message = format!(
        "{route} is not available on this frontend: monitor rules are set and only \
         /v1/chat/completions, /v1/responses, and /v1/messages are monitored"
    );
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "error": {
                "message": message,
                "type": ROUTE_NOT_MONITORED,
                "code": StatusCode::FORBIDDEN.as_u16(),
            }
        })),
    )
        .into_response()
}

/// Merge two MMP monitoring objects when a tool-call jail folds multiple input
/// chunks into one emitted chunk.
pub(crate) fn merge_monitoring_values(acc: &mut Option<Value>, incoming: Option<Value>) {
    let Some(incoming) = incoming else {
        return;
    };
    let Some(existing) = acc.as_mut() else {
        *acc = Some(incoming);
        return;
    };
    let (Some(dst), Some(src)) = (existing.as_object_mut(), incoming.as_object()) else {
        *existing = incoming;
        return;
    };
    for (k, v) in src {
        match k.as_str() {
            "events" => {
                if let Some(src_events) = v.as_object() {
                    let dst_events = dst
                        .entry("events")
                        .or_insert_with(|| Value::Object(serde_json::Map::new()));
                    if let Some(dst_map) = dst_events.as_object_mut() {
                        for (name, val) in src_events {
                            let merged =
                                match (dst_map.get(name).and_then(Value::as_f64), val.as_f64()) {
                                    (Some(a), Some(b)) => json!(a.max(b)),
                                    _ => val.clone(),
                                };
                            dst_map.insert(name.clone(), merged);
                        }
                    }
                }
            }
            "scores" => {
                if let Some(src_scores) = v.as_object() {
                    let dst_scores = dst
                        .entry("scores")
                        .or_insert_with(|| Value::Object(serde_json::Map::new()));
                    if let Some(dst_map) = dst_scores.as_object_mut() {
                        for (probe, entry) in src_scores {
                            if let Some(existing_vals) = dst_map
                                .get_mut(probe)
                                .and_then(|e| e.get_mut("values"))
                                .and_then(Value::as_array_mut)
                                && let Some(new_vals) =
                                    entry.get("values").and_then(Value::as_array)
                            {
                                existing_vals.extend(new_vals.iter().cloned());
                            } else {
                                dst_map.insert(probe.clone(), entry.clone());
                            }
                        }
                    }
                }
            }
            _ => {
                dst.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
}
