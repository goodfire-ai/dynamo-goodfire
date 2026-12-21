// SPDX-License-Identifier: Apache-2.0

//! Chat stream monitoring stage wrapping [`OpenAIChatCompletionsStreamingEngine`].
//!
//! Runs on Dynamo's internal chat stream before Responses/Anthropic format
//! conversion and before non-streaming aggregation, so `/v1/chat/completions`,
//! `/v1/responses`, and `/v1/messages` all share identical monitoring semantics.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use dynamo_runtime::{
    error::{DynamoError, ErrorClass},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, Error, ManyOut, ResponseStream, SingleIn,
        async_trait,
    },
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use futures::StreamExt;
use goodfire_monitor::{
    Error as MonitorError, MonitorEvent, MonitorSession, Status, StopSink, Ticket,
    adapter::StreamAdapter,
    chat::{self, ChatChunk, ChatRequest, OpenAiChat},
};
use serde_json::{Value, json};
use tokio::{
    sync::mpsc,
    task::{AbortHandle, JoinSet},
};
use tracing::{error, info};

use super::{
    MONITORING_REQUEST_CONTEXT_KEY, MonitorState, REQUESTED_MONITORS_FIELD,
    decisions::client_decisions,
};
use crate::preprocessor::ANNOTATION_PAYLOAD_USAGE;
use crate::protocols::common::invalid_argument_error;
use crate::protocols::openai::chat_completions::{
    MonitorChunkData, NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;

/// Wraps a chat streaming engine to enforce [`MonitorState`] on every request.
pub struct MonitoredChatEngine {
    inner: OpenAIChatCompletionsStreamingEngine,
    monitor: Arc<MonitorState>,
}

impl MonitoredChatEngine {
    pub fn new(inner: OpenAIChatCompletionsStreamingEngine, monitor: Arc<MonitorState>) -> Self {
        Self { inner, monitor }
    }
}

/// The OpenAI name of `chat_template_args`, as the monitor reads it.
const TEMPLATE_KWARGS: &str = "chat_template_kwargs";

/// Every field the client sent except `nvext`, including passthrough fields, as the monitor
/// and its judges read them.
pub(super) fn monitored_request(
    request: &NvCreateChatCompletionRequest,
) -> serde_json::Result<ChatRequest> {
    let mut fields = match serde_json::to_value(request)? {
        Value::Object(fields) => fields,
        _ => serde_json::Map::new(),
    };
    fields.remove("nvext");
    if let Some(args) = fields.remove("chat_template_args") {
        fields.insert("chat_template_kwargs".to_string(), args);
    }
    for (key, value) in request.passthrough_extra_fields() {
        fields.insert(key.to_string(), value.clone());
    }
    serde_json::from_value(Value::Object(fields))
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for MonitoredChatEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (mut request, mut context) = request.into_parts();

        // Drop any client-supplied `requested_monitors` so clients cannot bypass
        // or shrink the monitor set required by the rules file.
        request.unsupported_fields.remove(REQUESTED_MONITORS_FIELD);

        let include_usage = !request.inner.stream.unwrap_or(false)
            || request
                .inner
                .stream_options
                .as_ref()
                .is_some_and(|o| o.include_usage);

        if let Some(field) = super::caller_token_field(&request) {
            return Err(invalid_argument_error(format!(
                "{field} is not accepted with monitor rules: client token ids skip the \
                 tokenization the monitors read"
            )));
        }
        let mut chat_request = monitored_request(&request)
            .map_err(|e| invalid_argument_error(format!("invalid chat request: {e}")))?;
        // Check the client's own template args, not the operator defaults merged into them.
        let client_args = context
            .get_optional::<super::ClientTemplateArgs>(super::CLIENT_TEMPLATE_ARGS_CONTEXT_KEY)
            .ok()
            .flatten();
        let merged_args = client_args.as_ref().map(|client| {
            let merged = chat_request.other.remove(TEMPLATE_KWARGS);
            if let Some(args) = &client.0 {
                chat_request
                    .other
                    .insert(TEMPLATE_KWARGS.into(), json!(args));
            }
            merged
        });
        let checked = chat::validate_request(&chat_request);
        if let Some(merged) = merged_args {
            chat_request.other.remove(TEMPLATE_KWARGS);
            if let Some(merged) = merged {
                chat_request.other.insert(TEMPLATE_KWARGS.into(), merged);
            }
        }
        checked.map_err(|e| invalid_argument_error(e.to_string()))?;

        let request_id = {
            let id = context.id();
            if id.is_empty() {
                uuid::Uuid::new_v4().to_string()
            } else {
                id.to_owned()
            }
        };

        let (stop_tx, mut stop_rx) = mpsc::unbounded_channel();
        let sink: StopSink = Arc::new(move |reason| {
            let _ = stop_tx.send(reason);
        });

        let mut session = MonitorSession::new(
            OpenAiChat,
            request_id,
            chat_request,
            self.monitor.registry.clone(),
            self.monitor.session_config.clone(),
            sink,
        )
        .map_err(|e| invalid_argument_error(e.to_string()))?;

        // Inject the required monitors into PreprocessedRequest.extra_args.monitoring.
        context.insert(
            MONITORING_REQUEST_CONTEXT_KEY,
            self.monitor.worker_monitoring_request(),
        );

        let upstream = self.inner.generate(context.map(|_| request)).await?;
        let upstream_ctx = upstream.context();
        let stream_ctx = upstream_ctx.clone();

        let expose_scores = self.monitor.expose_scores;
        let expose_decisions = self.monitor.expose_decisions;
        let content_filter_message = self.monitor.content_filter_message.clone();

        let out_stream = async_stream::stream! {
            let mut upstream = Some(upstream);
            let mut callbacks: JoinSet<(Ticket, Result<(), MonitorError>)> = JoinSet::new();
            let mut handles: HashMap<Ticket, AbortHandle> = HashMap::new();
            let mut held_for_decisions: Vec<NvCreateChatCompletionStreamResponse> = Vec::new();
            let mut saved_prompt_logprobs = None;
            let mut terminal_error: Option<MonitorError> = None;

            loop {
                enum Event {
                    Stop(Option<String>),
                    Callback(Option<Result<(Ticket, Result<(), MonitorError>), tokio::task::JoinError>>),
                    Upstream(Option<Annotated<NvCreateChatCompletionStreamResponse>>),
                }

                let ev = tokio::select! {
                    biased;
                    // Stops first: a callback's stop must apply before its completion
                    // so withheld output is never released.
                    reason = stop_rx.recv() => Event::Stop(reason),
                    joined = callbacks.join_next(), if !callbacks.is_empty() => Event::Callback(joined),
                    item = next_upstream(&mut upstream), if upstream.is_some() => Event::Upstream(item),
                    else => {
                        terminal_error = Some(MonitorError::Protocol("monitor session stalled".into()));
                        break;
                    }
                };

                let step_result = match ev {
                    Event::Stop(Some(reason)) => session.stop(reason),
                    Event::Stop(None) => Err(MonitorError::Protocol("stop channel closed".into())),
                    Event::Callback(Some(Ok((ticket, result)))) => {
                        handles.remove(&ticket);
                        session.complete(ticket, result)
                    }
                    Event::Callback(Some(Err(join))) if join.is_cancelled() => continue,
                    Event::Callback(Some(Err(join))) => {
                        Err(MonitorError::Callback(format!("callback panicked: {join}")))
                    }
                    Event::Callback(None) => continue,
                    Event::Upstream(Some(item)) => {
                        if item.is_error() {
                            drop(upstream);
                            callbacks.abort_all();
                            yield item;
                            return;
                        }
                        if item.data.is_none()
                            || item.event.as_deref() == Some(ANNOTATION_PAYLOAD_USAGE)
                        {
                            yield item;
                            continue;
                        }
                        let mut resp = item.data.expect("checked is_some above");
                        if let Some(plp) = resp.prompt_logprobs.take() {
                            saved_prompt_logprobs = Some(plp);
                        }
                        match to_chat_chunk(resp) {
                            Ok(chunk) => session.push(chunk),
                            Err(err) => Err(err),
                        }
                    }
                    Event::Upstream(None) => {
                        upstream = None;
                        session.end_of_input()
                    }
                };

                let step = match step_result {
                    Ok(step) => step,
                    Err(err) => {
                        terminal_error = Some(err);
                        break;
                    }
                };

                for mut chunk in step.release {
                    replace_filtered_content(&mut chunk, content_filter_message.as_deref());
                    let scores = if expose_scores {
                        match OpenAiChat.monitor_values(&chunk) {
                            Ok(scores) => scores,
                            Err(err) => {
                                terminal_error = Some(err);
                                break;
                            }
                        }
                    } else {
                        Vec::new()
                    };
                    let is_finish = chunk.choices.iter().any(|c| c.finish_reason.is_some());
                    let is_content_filter = chunk
                        .choices
                        .iter()
                        .any(|c| c.finish_reason.as_deref() == Some("content_filter"));
                    let Some(client) = chat::client_chunk(chunk, include_usage) else {
                        continue;
                    };
                    let mut out_resp = match from_chat_chunk(client) {
                        Ok(resp) => resp,
                        Err(err) => {
                            terminal_error = Some(err);
                            break;
                        }
                    };
                    if is_finish && !is_content_filter {
                        out_resp.prompt_logprobs = saved_prompt_logprobs.take();
                    }
                    if expose_scores {
                        let monitor_data = out_resp
                            .monitor
                            .get_or_insert_with(|| Box::new(MonitorChunkData::default()));
                        if !scores.is_empty() {
                            let map: serde_json::Map<String, Value> = scores
                                .into_iter()
                                .map(|(name, v)| (name, json!(v)))
                                .collect();
                            monitor_data.delta_scores = Some(Value::Object(map));
                        }
                        if is_finish {
                            monitor_data.scores = Some(score_summary(session.events()));
                        }
                    }
                    if expose_decisions && (is_finish || !held_for_decisions.is_empty()) {
                        held_for_decisions.push(out_resp);
                    } else {
                        yield Annotated::from_data(out_resp);
                    }
                }

                if terminal_error.is_some() {
                    break;
                }

                for dispatch in step.dispatch {
                    let (ticket, future) = dispatch.into_future();
                    let handle = callbacks.spawn(async move { (ticket, future.await) });
                    handles.insert(ticket, handle);
                }
                for ticket in step.abort {
                    if let Some(handle) = handles.remove(&ticket) {
                        handle.abort();
                    }
                }

                match session.status() {
                    Status::Streaming => {}
                    Status::Complete => break,
                    Status::Stopped { reason } => {
                        info!(
                            request_id = session.request_id(),
                            reason,
                            "response stopped by monitor"
                        );
                        upstream_ctx.stop_generating();
                        upstream = None;
                        break;
                    }
                    Status::Failed => {
                        terminal_error = Some(MonitorError::Callback("session failed".into()));
                        break;
                    }
                }
            }

            if let Some(err) = terminal_error {
                error!(%err, request_id = session.request_id(), "monitored chat stream failed");
                upstream_ctx.stop_generating();
                drop(upstream);
                callbacks.abort_all();
                yield Annotated::from_err(monitor_error_to_dynamo(err));
                return;
            }

            if expose_decisions && !held_for_decisions.is_empty() {
                let decisions = client_decisions(&session.decisions());
                for mut resp in held_for_decisions {
                    if resp.inner.choices.iter().any(|c| c.finish_reason.is_some()) {
                        resp.monitor
                            .get_or_insert_with(|| Box::new(MonitorChunkData::default()))
                            .decisions = Some(decisions.clone());
                    }
                    yield Annotated::from_data(resp);
                }
            }
        };

        Ok(ResponseStream::new(Box::pin(out_stream), stream_ctx))
    }
}

async fn next_upstream(
    upstream: &mut Option<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>>,
) -> Option<Annotated<NvCreateChatCompletionStreamResponse>> {
    match upstream {
        Some(stream) => stream.next().await,
        None => std::future::pending().await,
    }
}

/// Convert a Dynamo chat chunk into a `goodfire-monitor` [`ChatChunk`],
/// placing `resp.monitor.monitoring` onto `choices[0].delta.monitoring`.
fn to_chat_chunk(
    mut resp: NvCreateChatCompletionStreamResponse,
) -> Result<ChatChunk, MonitorError> {
    let monitoring = resp.monitor.take().and_then(|m| m.monitoring);
    let mut value = serde_json::to_value(&resp)
        .map_err(|e| MonitorError::Protocol(format!("cannot serialize chat chunk: {e}")))?;

    if let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut)
        && let Some((last, rest)) = choices.split_last_mut()
        && let Some(monitoring) = monitoring
    {
        // Monitored requests require n=1. Move the payload for that case.
        for choice in rest {
            if let Some(delta) = choice.get_mut("delta").and_then(Value::as_object_mut) {
                delta.insert("monitoring".to_owned(), monitoring.clone());
            }
        }
        if let Some(delta) = last.get_mut("delta").and_then(Value::as_object_mut) {
            delta.insert("monitoring".to_owned(), monitoring);
        }
    }

    ChatChunk::try_from(value)
}

/// Convert a client-ready [`ChatChunk`] (already passed through `chat::client_chunk`,
/// whose serialization strips `delta.monitoring`) back into Dynamo's chunk type.
fn from_chat_chunk(chunk: ChatChunk) -> Result<NvCreateChatCompletionStreamResponse, MonitorError> {
    let value = serde_json::to_value(&chunk)
        .map_err(|e| MonitorError::Protocol(format!("cannot serialize client chunk: {e}")))?;
    serde_json::from_value(value)
        .map_err(|e| MonitorError::Protocol(format!("cannot deserialize client chunk: {e}")))
}

/// Replace the filtered finish delta with `content_filter_message` when set.
/// Rules validation guarantees `hold = "full"` whenever this is configured.
fn replace_filtered_content(chunk: &mut ChatChunk, message: Option<&str>) {
    let Some(message) = message else {
        return;
    };
    for choice in &mut chunk.choices {
        if choice.finish_reason.as_deref() != Some("content_filter") {
            continue;
        }
        choice.delta.content = Some(message.to_owned());
        choice.delta.reasoning_content = None;
        choice.delta.other.clear();
        choice
            .delta
            .other
            .insert("role".to_owned(), json!("assistant"));
    }
}

/// `{monitor: {"max": S, "values": [[position, S], ...]}}` over `events`, matching `smg-goodfire`.
fn score_summary(events: &[MonitorEvent]) -> Value {
    let mut by_monitor: BTreeMap<&str, (f64, Vec<Value>)> = BTreeMap::new();
    for event in events {
        let (max, values) = by_monitor
            .entry(event.monitor.as_str())
            .or_insert((f64::NEG_INFINITY, Vec::new()));
        *max = max.max(event.value);
        values.push(json!([event.position, event.value]));
    }
    by_monitor
        .into_iter()
        .map(|(monitor, (max, values))| (monitor.to_owned(), json!({"max": max, "values": values})))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

fn monitor_error_to_dynamo(err: MonitorError) -> DynamoError {
    let class = match &err {
        MonitorError::Callback(_) => ErrorClass::Internal,
        MonitorError::Configuration(_) => ErrorClass::InvalidRequest,
        MonitorError::Protocol(_) | MonitorError::Closed => ErrorClass::BackendProtocol,
    };
    DynamoError::builder()
        .class(class)
        .message(err.to_string())
        .build()
}
