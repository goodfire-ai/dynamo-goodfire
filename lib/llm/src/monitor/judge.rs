// SPDX-License-Identifier: Apache-2.0

//! HTTP transport for `goodfire-monitor` LLM judges over `reqwest`.

use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use goodfire_monitor::{
    Error as MonitorError, Result as MonitorResult,
    judge::{JudgeConfig, Transport},
};
use serde_json::Value;
use tracing::debug;

/// Maximum number of characters from a non-2xx judge error body to quote.
const ERROR_BODY_CHARS: usize = 300;

/// Sends a judge's OpenAI chat-completions request to `config.url()` with an
/// optional bearer token and configured timeout.
pub(super) struct HttpTransport {
    client: reqwest::Client,
    url: String,
    model: String,
    api_key: Option<String>,
    timeout_seconds: u64,
}

impl HttpTransport {
    pub(super) fn new(config: &JudgeConfig, api_key: Option<String>) -> Result<Self, String> {
        let url = config.url();
        let timeout = Duration::from_secs(config.timeout_seconds);
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|e| format!("failed to build judge HTTP client: {e}"))?;
        Ok(Self {
            client,
            url,
            model: config.model.clone(),
            api_key,
            timeout_seconds: config.timeout_seconds,
        })
    }
}

impl Transport for HttpTransport {
    fn send(&self, body: Value) -> BoxFuture<'static, MonitorResult<Value>> {
        let mut request = self.client.post(&self.url).json(&body);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let url = self.url.clone();
        let model = self.model.clone();
        let timeout_seconds = self.timeout_seconds;
        Box::pin(async move {
            let started = Instant::now();
            let failed = |e: reqwest::Error| {
                if e.is_timeout() {
                    failure(format!("{url} timed out after {timeout_seconds}s"))
                } else {
                    failure(format!("{url} failed: {e}"))
                }
            };
            let response = request.send().await.map_err(failed)?;
            let status = response.status();
            let text = response.text().await.map_err(failed)?;
            debug!(
                %url,
                model,
                status = status.as_u16(),
                elapsed_ms = started.elapsed().as_millis() as u64,
                "judge endpoint answered"
            );
            if !status.is_success() {
                let quoted: String = text.chars().take(ERROR_BODY_CHARS).collect();
                return Err(failure(format!("{url} answered {status}: {quoted}")));
            }
            serde_json::from_str(&text)
                .map_err(|e| failure(format!("{url} answered with invalid json: {e}")))
        })
    }
}

fn failure(message: String) -> MonitorError {
    MonitorError::Callback(format!("judge request to {message}"))
}
