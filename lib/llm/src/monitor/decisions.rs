// SPDX-License-Identifier: Apache-2.0

//! Confirmed rule decisions reported to clients when `expose_decisions = true`.

pub use goodfire_monitor::FiredDecision;
use serde_json::{Value, json};

/// Wire representation of one confirmed decision inside `monitor_decisions`.
pub fn client_decision(decision: &FiredDecision) -> Value {
    json!({
        "rule": decision.rule,
        "monitor": decision.monitor,
        "action": decision.action.as_str(),
    })
}

/// Wire array for `monitor_decisions` on a finished choice.
pub(super) fn client_decisions(decisions: &[FiredDecision]) -> Value {
    decisions.iter().map(client_decision).collect()
}
