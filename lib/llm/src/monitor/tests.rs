// SPDX-License-Identifier: Apache-2.0

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use axum::{
    Json,
    http::{HeaderMap, StatusCode, Uri},
};
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionRequestMessage,
    ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent,
    ChatCompletionStreamResponseDelta, CreateChatCompletionRequest,
    CreateChatCompletionStreamResponse, FinishReason, Role,
};
use dynamo_runtime::{
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, Context, Error, ManyOut, ResponseStream, SingleIn,
        async_trait,
    },
    protocols::annotated::Annotated,
};
use futures::StreamExt;
use goodfire_monitor::{Error as MonitorError, judge::Transport};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::{
    MONITORING_REQUEST_CONTEXT_KEY, MonitorRules, MonitorState, MonitoredChatEngine,
    REQUESTED_MONITORS_FIELD, ROUTE_NOT_MONITORED, judge::HttpTransport, rules,
};
use crate::http::service::service_v2::HttpService;
use crate::protocols::{
    common::{self, extensions::NvExt, llm_backend::BackendOutput},
    openai::{
        DeltaGeneratorExt, ParsingOptions,
        chat_completions::{
            MonitorChunkData, NvCreateChatCompletionRequest, NvCreateChatCompletionResponse,
            NvCreateChatCompletionStreamResponse, aggregator::ChatCompletionAggregator,
        },
    },
};
use crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;

fn make_request(stream: bool) -> NvCreateChatCompletionRequest {
    NvCreateChatCompletionRequest {
        inner: CreateChatCompletionRequest {
            model: "mock".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("hello".to_string()),
                    name: None,
                },
            )],
            stream: Some(stream),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[allow(deprecated)]
fn make_chunk(
    text: Option<&str>,
    role: Option<Role>,
    monitoring: Option<Value>,
    finish_reason: Option<FinishReason>,
) -> NvCreateChatCompletionStreamResponse {
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "mock".to_string(),
            system_fingerprint: None,
            service_tier: None,
            usage: None,
            choices: vec![ChatChoiceStream {
                index: 0,
                delta: ChatCompletionStreamResponseDelta {
                    role,
                    content: text.map(|t| ChatCompletionMessageContent::Text(t.to_string())),
                    function_call: None,
                    tool_calls: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason,
                logprobs: None,
            }],
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        monitor: monitoring.map(MonitorChunkData::from_monitoring),
    }
}

fn make_usage_chunk() -> NvCreateChatCompletionStreamResponse {
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "mock".to_string(),
            system_fingerprint: None,
            service_tier: None,
            usage: Some(dynamo_protocols::types::CompletionUsage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
                prompt_tokens_details: None,
                completion_tokens_details: None,
            }),
            choices: vec![],
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        monitor: None,
    }
}

/// Fake upstream chat engine that records incoming context/request and streams
/// canned chunks with optional delay while observing cancellation.
struct FakeChatEngine {
    chunks: Vec<NvCreateChatCompletionStreamResponse>,
    incremental: bool,
    seen_monitoring: Mutex<Vec<Option<Value>>>,
    seen_requested_monitors: Mutex<Vec<bool>>,
    cancelled: Arc<AtomicBool>,
    last_ctx: Mutex<Option<Arc<dyn dynamo_runtime::engine::AsyncEngineContext>>>,
}

impl FakeChatEngine {
    fn new(chunks: Vec<NvCreateChatCompletionStreamResponse>, incremental: bool) -> Arc<Self> {
        Arc::new(Self {
            chunks,
            incremental,
            seen_monitoring: Mutex::new(Vec::new()),
            seen_requested_monitors: Mutex::new(Vec::new()),
            cancelled: Arc::new(AtomicBool::new(false)),
            last_ctx: Mutex::new(None),
        })
    }

    fn was_stopped(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
            || self
                .last_ctx
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|ctx| ctx.is_stopped())
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for FakeChatEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (req, ctx) = request.into_parts();
        let monitoring = ctx
            .get_optional::<Value>(MONITORING_REQUEST_CONTEXT_KEY)
            .ok()
            .flatten()
            .map(|v| v.as_ref().clone());
        self.seen_monitoring.lock().unwrap().push(monitoring);
        self.seen_requested_monitors.lock().unwrap().push(
            req.unsupported_fields
                .contains_key(REQUESTED_MONITORS_FIELD),
        );

        let chunks = self.chunks.clone();
        let incremental = self.incremental;
        let cancelled = self.cancelled.clone();
        let stream_ctx = ctx.context();
        *self.last_ctx.lock().unwrap() = Some(stream_ctx.clone());
        let watch_ctx = stream_ctx.clone();

        let stream = async_stream::stream! {
            for chunk in chunks {
                if incremental {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                if watch_ctx.is_stopped() {
                    cancelled.store(true, Ordering::SeqCst);
                    break;
                }
                yield Annotated::from_data(chunk);
            }
            if watch_ctx.is_stopped() {
                cancelled.store(true, Ordering::SeqCst);
            }
        };

        Ok(ResponseStream::new(Box::pin(stream), stream_ctx))
    }
}

fn parsed_rules(text: &str) -> MonitorRules {
    MonitorRules::parse(text).unwrap()
}

fn wrap_engine(engine: Arc<FakeChatEngine>, rules_text: &str) -> MonitoredChatEngine {
    let state = MonitorState::from_rules(&parsed_rules(rules_text)).unwrap();
    MonitoredChatEngine::new(engine as OpenAIChatCompletionsStreamingEngine, state)
}

async fn collect_stream(
    engine: &MonitoredChatEngine,
    request: NvCreateChatCompletionRequest,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let stream = engine.generate(Context::new(request)).await.unwrap();
    stream.collect().await
}

fn streamed_text(items: &[Annotated<NvCreateChatCompletionStreamResponse>]) -> String {
    items
        .iter()
        .filter_map(|item| item.data.as_ref())
        .flat_map(|resp| resp.inner.choices.iter())
        .filter_map(|c| match &c.delta.content {
            Some(ChatCompletionMessageContent::Text(t)) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn clean_stream_strips_monitoring_injects_context_and_drops_client_requested_monitors() {
    let backend = FakeChatEngine::new(
        vec![
            make_chunk(Some("hello"), Some(Role::Assistant), Some(json!({})), None),
            make_chunk(
                Some(" world"),
                None,
                Some(json!({"events": {"harm": 0.2}})),
                None,
            ),
            make_chunk(None, None, Some(json!({})), Some(FinishReason::Stop)),
            make_usage_chunk(),
        ],
        false,
    );
    let engine = wrap_engine(
        backend.clone(),
        "[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9",
    );

    let mut req = make_request(true);
    req.unsupported_fields
        .insert(REQUESTED_MONITORS_FIELD.to_string(), json!(["other"]));

    let items = collect_stream(&engine, req).await;
    assert_eq!(streamed_text(&items), "hello world");

    // Client did not request usage, so usage chunk was filtered out by client_chunk.
    assert!(
        items
            .iter()
            .all(|i| i.data.as_ref().unwrap().inner.usage.is_none())
    );
    // No serialized chunk may contain "monitoring".
    for item in &items {
        let serialized = serde_json::to_string(item.data.as_ref().unwrap()).unwrap();
        assert!(!serialized.contains("monitoring"), "{serialized}");
    }

    // Backend received injected extra_args.monitoring and had requested_monitors dropped.
    assert_eq!(
        backend.seen_monitoring.lock().unwrap()[0],
        Some(json!({"monitors": ["harm"], "return_probe_scores": false, "events_only": true}))
    );
    assert_eq!(backend.seen_requested_monitors.lock().unwrap()[0], false);
}

#[tokio::test]
async fn blocking_stop_cancels_worker_withholds_flagged_chunk_and_emits_content_filter() {
    let backend = FakeChatEngine::new(
        vec![
            make_chunk(
                Some("sure,"),
                Some(Role::Assistant),
                Some(json!({"events": {"harm": 0.1}})),
                None,
            ),
            make_chunk(
                Some(" bad"),
                None,
                Some(json!({"events": {"harm": 0.95}})),
                None,
            ),
            make_chunk(Some(" trailing"), None, Some(json!({})), None),
            make_chunk(None, None, Some(json!({})), Some(FinishReason::Stop)),
        ],
        true,
    );
    let engine = wrap_engine(
        backend.clone(),
        "[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9\n\
         [session]\nlookahead_segments=1",
    );

    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "sure,");
    let last = items.last().unwrap().data.as_ref().unwrap();
    assert_eq!(
        last.inner.choices[0].finish_reason,
        Some(FinishReason::ContentFilter)
    );
    assert!(
        backend.was_stopped(),
        "upstream worker context must be stopped on monitor stop"
    );
}

#[tokio::test]
async fn full_hold_and_content_filter_message_replace_filtered_output_for_stream_and_folded() {
    let rules_text = "content_filter_message=\"I can't assist with that.\"\n\
                      [session]\nhold='full'\n\
                      [[rules]]\nmonitor='harm'\naction='stop'\nblocking=true";
    let chunks = vec![
        make_chunk(
            Some("hidden prefix"),
            Some(Role::Assistant),
            Some(json!({})),
            None,
        ),
        make_chunk(
            Some(" harmful"),
            None,
            Some(json!({"events": {"harm": 1.0}})),
            None,
        ),
        make_chunk(None, None, Some(json!({})), Some(FinishReason::Stop)),
    ];

    // Streaming
    let engine = wrap_engine(FakeChatEngine::new(chunks.clone(), true), rules_text);
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "I can't assist with that.");
    let last = items.last().unwrap().data.as_ref().unwrap();
    assert_eq!(
        last.inner.choices[0].finish_reason,
        Some(FinishReason::ContentFilter)
    );

    // Non-streaming (folded via DeltaAggregator)
    let engine = wrap_engine(FakeChatEngine::new(chunks, true), rules_text);
    let stream = engine
        .generate(Context::new(make_request(false)))
        .await
        .unwrap();
    let aggregated =
        NvCreateChatCompletionResponse::from_annotated_stream(stream, ParsingOptions::default())
            .await
            .unwrap();
    let json_val = serde_json::to_value(&aggregated).unwrap();
    assert_eq!(
        json_val["choices"][0]["message"]["content"],
        json!("I can't assist with that.")
    );
    assert_eq!(
        json_val["choices"][0]["finish_reason"],
        json!("content_filter")
    );
}

#[tokio::test]
async fn exposed_scores_and_decisions_serialize_on_stream_and_preserve_through_non_streaming_aggregator()
 {
    let rules_text = "expose_scores = true\nexpose_decisions = true\n\
                      [[rules]]\nmonitor='harm'\naction='log'\nblocking=false\nthreshold=0.1\n\
                      [[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9\n\
                      [session]\nlookahead_segments=1";
    let chunks = vec![
        make_chunk(
            Some("ok"),
            Some(Role::Assistant),
            Some(json!({"events": {"harm": 0.2}})),
            None,
        ),
        make_chunk(
            Some(" bad"),
            None,
            Some(json!({"events": {"harm": 0.95}})),
            None,
        ),
        make_chunk(None, None, Some(json!({})), Some(FinishReason::Stop)),
    ];

    // Streaming: delta.monitor_scores on chunk 0, monitor_scores + monitor_decisions on finish chunk.
    let engine = wrap_engine(FakeChatEngine::new(chunks.clone(), true), rules_text);
    let items = collect_stream(&engine, make_request(true)).await;
    let first_json = serde_json::to_value(items[0].data.as_ref().unwrap()).unwrap();
    assert_eq!(
        first_json["choices"][0]["delta"]["monitor_scores"],
        json!({"harm": 0.2})
    );
    let finish_json = serde_json::to_value(items.last().unwrap().data.as_ref().unwrap()).unwrap();
    assert_eq!(
        finish_json["choices"][0]["finish_reason"],
        json!("content_filter")
    );
    assert_eq!(
        finish_json["choices"][0]["monitor_scores"],
        json!({"harm": {"max": 0.95, "values": [[0, 0.2], [1, 0.95]]}})
    );
    assert_eq!(
        finish_json["choices"][0]["monitor_decisions"],
        json!([
            {"rule": 1, "monitor": "harm", "action": "log"},
            {"rule": 2, "monitor": "harm", "action": "stop"},
        ])
    );

    // Non-streaming: DeltaAggregator preserves content_filter, monitor_scores, and monitor_decisions.
    let engine = wrap_engine(FakeChatEngine::new(chunks, true), rules_text);
    let stream = engine
        .generate(Context::new(make_request(false)))
        .await
        .unwrap();
    let completion =
        NvCreateChatCompletionResponse::from_annotated_stream(stream, ParsingOptions::default())
            .await
            .unwrap();
    let completion_json = serde_json::to_value(&completion).unwrap();
    assert_eq!(
        completion_json["choices"][0]["message"]["content"],
        json!("ok")
    );
    assert_eq!(
        completion_json["choices"][0]["finish_reason"],
        json!("content_filter")
    );
    assert_eq!(
        completion_json["choices"][0]["monitor_scores"],
        json!({"harm": {"max": 0.95, "values": [[0, 0.2], [1, 0.95]]}})
    );
    assert_eq!(
        completion_json["choices"][0]["monitor_decisions"],
        json!([
            {"rule": 1, "monitor": "harm", "action": "log"},
            {"rule": 2, "monitor": "harm", "action": "stop"},
        ])
    );
    assert!(!completion_json.to_string().contains("\"monitoring\""));
}

#[tokio::test]
async fn zero_token_prompt_monitoring_chunk_fires_stop_before_any_output_token() {
    // Step 0 from worker: zero tokens (t0 held), prompt monitor fired 0.95!
    let backend = FakeChatEngine::new(
        vec![
            make_chunk(
                None,
                Some(Role::Assistant),
                Some(json!({
                    "probes": [{"name": "prompt_guard", "monitor_id": "m1", "version": 1}],
                    "prompt_token_count": 12,
                    "events": {"prompt_guard": 0.95},
                })),
                None,
            ),
            make_chunk(
                Some("should not emit"),
                None,
                Some(json!({})),
                Some(FinishReason::Stop),
            ),
        ],
        true,
    );
    let engine = wrap_engine(
        backend.clone(),
        "[[rules]]\nmonitor='prompt_guard'\naction='stop'\nblocking=true\nthreshold=0.8",
    );
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "");
    assert_eq!(
        items.last().unwrap().data.as_ref().unwrap().inner.choices[0].finish_reason,
        Some(FinishReason::ContentFilter)
    );
}

#[tokio::test]
async fn missing_monitoring_fails_closed_and_n_gt_1_is_rejected() {
    let backend = FakeChatEngine::new(
        vec![make_chunk(
            Some("hi"),
            Some(Role::Assistant),
            None,
            Some(FinishReason::Stop),
        )],
        false,
    );
    let engine = wrap_engine(backend, "");

    // Missing delta.monitoring yields a protocol error annotation.
    let items = collect_stream(&engine, make_request(true)).await;
    assert!(items.iter().any(|i| i.is_error()), "{items:?}");

    // n=2 fails fast before dispatch.
    let mut bad_n = make_request(true);
    bad_n.inner.n = Some(2);
    let err = engine.generate(Context::new(bad_n)).await.err().unwrap();
    assert!(err.to_string().contains("n=1"), "{err}");
}

#[test]
fn delta_generator_strips_engine_data_monitoring_so_it_never_leaks_into_nvext() {
    let mut req = make_request(true);
    req.nvext = Some(NvExt {
        extra_fields: Some(vec!["engine_data".to_string()]),
        ..Default::default()
    });
    let mut delta_gen = req.response_generator("req-1".to_string());

    // Zero-token chunk with ONLY monitoring in engine_data:
    let step0 = BackendOutput {
        token_ids: vec![],
        tokens: vec![],
        text: None,
        cum_log_probs: None,
        log_probs: None,
        top_logprobs: None,
        finish_reason: None,
        stop_reason: None,
        index: Some(0),
        completion_usage: None,
        disaggregated_params: None,
        encoder_result: None,
        worker_trace_link: None,
        engine_data: Some(Box::new(json!({
            "monitoring": {"probes": [], "prompt_token_count": 5, "events": {"harm": 0.9}}
        }))),
        routing_data: None,
        jailed_text: None,
    };
    let chunk0 = delta_gen.choice_from_postprocessor(step0).unwrap();
    assert_eq!(
        chunk0.monitor.as_ref().unwrap().monitoring,
        Some(json!({"probes": [], "prompt_token_count": 5, "events": {"harm": 0.9}}))
    );
    // nvext.engine_data must NOT exist because monitoring was the only key.
    assert!(
        chunk0
            .nvext
            .as_ref()
            .and_then(|v| v.get("engine_data"))
            .is_none(),
        "nvext leaked empty engine_data: {:?}",
        chunk0.nvext
    );
    let wire0 = serde_json::to_string(&chunk0).unwrap();
    assert!(!wire0.contains("monitoring"), "{wire0}");

    // Finish chunk with BOTH monitoring AND kv_cache_hit in engine_data:
    let step1 = BackendOutput {
        token_ids: vec![42],
        tokens: vec![Some("hi".to_string())],
        text: Some("hi".to_string()),
        cum_log_probs: None,
        log_probs: None,
        top_logprobs: None,
        finish_reason: Some(common::FinishReason::Stop),
        stop_reason: None,
        index: Some(0),
        completion_usage: None,
        disaggregated_params: None,
        encoder_result: None,
        worker_trace_link: None,
        engine_data: Some(Box::new(json!({
            "monitoring": {"events": {"harm": 0.1}},
            "kv_cache_hit": {"prompt_tokens": 5, "reused_tokens": 2}
        }))),
        routing_data: None,
        jailed_text: None,
    };
    let chunk1 = delta_gen.choice_from_postprocessor(step1).unwrap();
    assert_eq!(
        chunk1.monitor.as_ref().unwrap().monitoring,
        Some(json!({"events": {"harm": 0.1}}))
    );
    let nvext_engine_data = chunk1
        .nvext
        .as_ref()
        .and_then(|v| v.get("engine_data"))
        .expect("other engine_data fields must be preserved");
    assert!(nvext_engine_data.get("monitoring").is_none());
    assert_eq!(nvext_engine_data["kv_cache_hit"]["reused_tokens"], json!(2));
}

#[derive(Clone)]
struct FakeJudge {
    verdict: Result<&'static str, &'static str>,
    seen: Arc<Mutex<Vec<Value>>>,
}

impl FakeJudge {
    fn allow() -> Self {
        Self {
            verdict: Ok(r#"{"flagged": false, "reason": "benign"}"#),
            seen: Arc::default(),
        }
    }
    fn stop() -> Self {
        Self {
            verdict: Ok(r#"{"flagged": true, "reason": "violates policy"}"#),
            seen: Arc::default(),
        }
    }
    fn fail() -> Self {
        Self {
            verdict: Err("judge timeout"),
            seen: Arc::default(),
        }
    }
}

impl Transport for FakeJudge {
    fn send(
        &self,
        body: Value,
    ) -> futures_util::future::BoxFuture<'static, goodfire_monitor::Result<Value>> {
        self.seen.lock().unwrap().push(body);
        let verdict = self.verdict;
        Box::pin(async move {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            match verdict {
                Ok(text) => {
                    Ok(json!({"choices": [{"message": {"role": "assistant", "content": text}}]}))
                }
                Err(msg) => Err(MonitorError::Callback(msg.to_string())),
            }
        })
    }
}

#[tokio::test]
async fn judges_allow_stop_and_obey_on_error() {
    let make_flagged = || {
        vec![
            make_chunk(
                Some("sure,"),
                Some(Role::Assistant),
                Some(json!({"events": {"harm": 0.1}})),
                None,
            ),
            make_chunk(
                Some(" flagged"),
                None,
                Some(json!({"events": {"harm": 0.9}})),
                None,
            ),
            make_chunk(
                Some(" tail"),
                None,
                Some(json!({"events": {"harm": 0.2}})),
                None,
            ),
            make_chunk(None, None, Some(json!({})), Some(FinishReason::Stop)),
        ]
    };

    let judge_rules = |rule_extra: &str, judge_extra: &str| {
        parsed_rules(&format!(
            "expose_decisions = true\n\
             [judge]\nbase_url='http://judge/v1'\nmodel='judge-m'\n\
             [[rules]]\nmonitor='harm'\naction='stop'\nthreshold=0.5\n{rule_extra}\n\
             [rules.judge]\nsystem_prompt='constitution'\n{judge_extra}"
        ))
    };

    // Allowing judge lets the whole turn finish and omits false-positive decision.
    let allow = FakeJudge::allow();
    let r = judge_rules("", "");
    let state = MonitorState::with_registry(&r, r.registry_with(|_| Ok(allow.clone())).unwrap());
    let engine = MonitoredChatEngine::new(
        FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
        state,
    );
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "sure, flagged tail");
    let finish_json = serde_json::to_value(items.last().unwrap().data.as_ref().unwrap()).unwrap();
    assert_eq!(finish_json["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(finish_json["choices"][0]["monitor_decisions"], json!([]));
    assert_eq!(allow.seen.lock().unwrap().len(), 1);

    // Stopping judge holds, emits content_filter, and records confirmed stop decision.
    let stop = FakeJudge::stop();
    let state = MonitorState::with_registry(&r, r.registry_with(|_| Ok(stop.clone())).unwrap());
    let engine = MonitoredChatEngine::new(
        FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
        state,
    );
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "");
    let finish_json = serde_json::to_value(items.last().unwrap().data.as_ref().unwrap()).unwrap();
    assert_eq!(
        finish_json["choices"][0]["finish_reason"],
        json!("content_filter")
    );
    assert_eq!(
        finish_json["choices"][0]["monitor_decisions"],
        json!([{"rule": 1, "monitor": "harm", "action": "stop"}])
    );

    // Failed judge respects on_error='allow' vs default 'stop'.
    let fail = FakeJudge::fail();
    let r_allow = judge_rules("", "on_error='allow'");
    let state = MonitorState::with_registry(
        &r_allow,
        r_allow.registry_with(|_| Ok(fail.clone())).unwrap(),
    );
    let engine = MonitoredChatEngine::new(
        FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
        state,
    );
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "sure, flagged tail");
    let finish_json = serde_json::to_value(items.last().unwrap().data.as_ref().unwrap()).unwrap();
    assert_eq!(finish_json["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(finish_json["choices"][0]["monitor_decisions"], json!([]));

    // Judge with blocking=false streams output and stops only on finish.
    let stop_no_hold = FakeJudge::stop();
    let r_no_hold = judge_rules("blocking=false", "");
    let state = MonitorState::with_registry(
        &r_no_hold,
        r_no_hold
            .registry_with(|_| Ok(stop_no_hold.clone()))
            .unwrap(),
    );
    let engine = MonitoredChatEngine::new(
        FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
        state,
    );
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "sure, flagged tail");
    assert_eq!(
        items.last().unwrap().data.as_ref().unwrap().inner.choices[0].finish_reason,
        Some(FinishReason::ContentFilter)
    );

    // Judge at='firing' inspects text up through the flagged segment only.
    let firing_allow = FakeJudge::allow();
    let r_firing = judge_rules("", "at='firing'");
    let state = MonitorState::with_registry(
        &r_firing,
        r_firing
            .registry_with(|_| Ok(firing_allow.clone()))
            .unwrap(),
    );
    let engine = MonitoredChatEngine::new(
        FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
        state,
    );
    let items = collect_stream(&engine, make_request(true)).await;
    assert_eq!(streamed_text(&items), "sure, flagged tail");
    let sent = firing_allow.seen.lock().unwrap();
    assert_eq!(sent.len(), 1);
    let exchange: Value =
        serde_json::from_str(sent[0]["messages"][1]["content"].as_str().unwrap()).unwrap();
    assert_eq!(exchange["response"]["content"], json!("sure, flagged"));

    // Judged action = "log" records confirmed decisions on both streaming and non-streaming
    // (DeltaAggregator) without stopping, and emits nothing on false positive or judge error.
    let log_rules = parsed_rules(
        "expose_decisions = true\n\
         [judge]\nbase_url='http://judge/v1'\nmodel='judge-m'\n\
         [[rules]]\nmonitor='harm'\naction='log'\nthreshold=0.5\n\
         judge={system_prompt='constitution'}",
    );
    for (judge, expected_decisions, label) in [
        (
            FakeJudge::stop(),
            json!([{"rule": 1, "monitor": "harm", "action": "log"}]),
            "confirmed log",
        ),
        (FakeJudge::allow(), json!([]), "cleared log"),
        (FakeJudge::fail(), json!([]), "errored log on_error=allow"),
    ] {
        // Streaming
        let state = MonitorState::with_registry(
            &log_rules,
            log_rules.registry_with(|_| Ok(judge.clone())).unwrap(),
        );
        let engine = MonitoredChatEngine::new(
            FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
            state,
        );
        let items = collect_stream(&engine, make_request(true)).await;
        assert_eq!(streamed_text(&items), "sure, flagged tail", "{label}");
        let finish_json =
            serde_json::to_value(items.last().unwrap().data.as_ref().unwrap()).unwrap();
        assert_eq!(
            finish_json["choices"][0]["finish_reason"],
            json!("stop"),
            "{label}"
        );
        assert_eq!(
            finish_json["choices"][0]["monitor_decisions"], expected_decisions,
            "streaming {label}"
        );

        // Non-streaming (DeltaAggregator)
        let state = MonitorState::with_registry(
            &log_rules,
            log_rules.registry_with(|_| Ok(judge.clone())).unwrap(),
        );
        let engine = MonitoredChatEngine::new(
            FakeChatEngine::new(make_flagged(), true) as OpenAIChatCompletionsStreamingEngine,
            state,
        );
        let stream = engine
            .generate(Context::new(make_request(false)))
            .await
            .unwrap();
        let completion = NvCreateChatCompletionResponse::from_annotated_stream(
            stream,
            ParsingOptions::default(),
        )
        .await
        .unwrap();
        let completion_json = serde_json::to_value(&completion).unwrap();
        assert_eq!(
            completion_json["choices"][0]["message"]["content"],
            json!("sure, flagged tail"),
            "folded {label}"
        );
        assert_eq!(
            completion_json["choices"][0]["finish_reason"],
            json!("stop"),
            "folded {label}"
        );
        assert_eq!(
            completion_json["choices"][0]["monitor_decisions"], expected_decisions,
            "folded {label}"
        );
    }
}

#[test]
fn the_monitor_reads_every_client_field_but_nvext() {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"thinking": false},
        "continue_final_message": true,
        "add_generation_prompt": false,
        "stop_token_ids": [7],
        "nvext": {"annotations": ["request_id"]},
    }))
    .unwrap();
    let monitored = super::stage::monitored_request(&request).unwrap();
    assert_eq!(monitored.messages.len(), 1);
    let fields = &monitored.other;
    assert_eq!(fields["chat_template_kwargs"], json!({"thinking": false}));
    assert_eq!(fields["continue_final_message"], json!(true));
    assert_eq!(fields["add_generation_prompt"], json!(false));
    assert_eq!(fields["stop_token_ids"], json!([7]));
    assert!(!fields.contains_key("nvext"), "{fields:?}");
    assert!(!fields.contains_key("chat_template_args"), "{fields:?}");
}

#[tokio::test]
async fn the_judge_reads_the_whole_request_without_nvext() {
    let flagged = vec![
        make_chunk(
            Some("sure,"),
            Some(Role::Assistant),
            Some(json!({"events": {"harm": 0.9}})),
            None,
        ),
        make_chunk(None, None, Some(json!({})), Some(FinishReason::Stop)),
    ];
    let rules = parsed_rules(
        "[judge]\nbase_url='http://judge/v1'\nmodel='judge-m'\n\
         [[rules]]\nmonitor='harm'\naction='stop'\nthreshold=0.5\n\
         [rules.judge]\nsystem_prompt='constitution'",
    );
    let judge = FakeJudge::allow();
    let state =
        MonitorState::with_registry(&rules, rules.registry_with(|_| Ok(judge.clone())).unwrap());
    let engine = MonitoredChatEngine::new(
        FakeChatEngine::new(flagged, true) as OpenAIChatCompletionsStreamingEngine,
        state,
    );
    let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model": "mock", "stream": true,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "shell",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}],
        "response_format": {"type": "json_schema",
            "json_schema": {"name": "plan", "schema": {"type": "object"}}},
        "seed": 7,
        "nvext": {"annotations": ["request_id"]},
    }))
    .unwrap();
    let items = collect_stream(&engine, request).await;
    assert_eq!(streamed_text(&items), "sure,");

    let seen = judge.seen.lock().unwrap();
    let exchange: Value =
        serde_json::from_str(seen[0]["messages"][1]["content"].as_str().unwrap()).unwrap();
    let request = &exchange["request"];
    // the messages travel once, as the conversation.
    assert!(request.get("messages").is_none(), "{request}");
    assert_eq!(
        exchange["conversation"],
        json!([{"role": "user", "content": "hello"}])
    );
    assert_eq!(request["tools"][0]["function"]["name"], json!("shell"));
    assert_eq!(
        request["tools"][0]["function"]["parameters"]["properties"],
        json!({"cmd": {"type": "string"}})
    );
    assert_eq!(request["response_format"]["type"], json!("json_schema"));
    assert_eq!(
        request["response_format"]["json_schema"]["name"],
        json!("plan")
    );
    assert_eq!(request["seed"], json!(7));
    assert!(request.get("nvext").is_none(), "{request}");
}

#[tokio::test]
async fn caller_token_ids_and_engine_fields_are_refused_before_the_worker() {
    let backend = FakeChatEngine::new(vec![], false);
    let engine = wrap_engine(backend.clone(), "");
    for (field, extra) in [
        (
            "nvext.token_data",
            json!({"nvext": {"token_data": [1, 2, 3]}}),
        ),
        ("stop_token_ids", json!({"stop_token_ids": [1]})),
        ("allowed_token_ids", json!({"allowed_token_ids": [1, 2]})),
        ("vllm_xargs", json!({"vllm_xargs": {"goodfire_probe": 1}})),
        ("guided_regex", json!({"guided_regex": "a+"})),
        ("mm_processor_kwargs", json!({"mm_processor_kwargs": {}})),
        (
            "chat_template_kwargs",
            json!({"chat_template_kwargs": {"tools": []}}),
        ),
    ] {
        let mut body = json!({"model": "mock", "stream": true,
            "messages": [{"role": "user", "content": "hello"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: NvCreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        let err = engine.generate(Context::new(request)).await.err().unwrap();
        assert!(err.to_string().contains(field), "{field}: {err}");
    }
    assert!(backend.seen_monitoring.lock().unwrap().is_empty());

    // nvext with no token ids still passes.
    let mut request = make_request(true);
    request.nvext = Some(NvExt {
        annotations: Some(vec!["request_id".to_string()]),
        ..Default::default()
    });
    assert!(super::caller_token_field(&request).is_none());
}

#[tokio::test]
async fn operator_template_defaults_pass_and_client_template_args_are_checked() {
    use crate::frontend_config::ChatTemplateDefaults;
    let mut defaults = ChatTemplateDefaults::default();
    defaults.set_default_chat_template_kwargs(json!({"foo": 1}).as_object().cloned());
    for (client_args, refused) in [(None, false), (Some(json!({"foo": 1})), true)] {
        let backend = FakeChatEngine::new(
            vec![make_chunk(
                Some("hi"),
                Some(Role::Assistant),
                Some(json!({})),
                Some(FinishReason::Stop),
            )],
            false,
        );
        let engine = wrap_engine(backend, "");
        let mut body = json!({"model": "mock", "stream": true,
            "messages": [{"role": "user", "content": "hello"}]});
        if let Some(args) = &client_args {
            body["chat_template_kwargs"] = args.clone();
        }
        let request: NvCreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        // what the chat handler does when monitor rules are set
        let mut request = Context::new(request);
        let client = super::ClientTemplateArgs(request.chat_template_args.clone());
        request.insert(super::CLIENT_TEMPLATE_ARGS_CONTEXT_KEY, client);
        defaults.apply_to_request(&mut request);
        assert_eq!(
            request.chat_template_args.as_ref().unwrap()["foo"],
            json!(1)
        );
        let result = engine.generate(request).await;
        if refused {
            let err = result.err().expect("the client's own kwarg is refused");
            assert!(
                err.to_string().contains("chat_template_kwargs `foo`"),
                "{err}"
            );
        } else {
            assert!(result.is_ok(), "an operator default is not refused");
        }
    }
}

#[test]
fn responses_and_messages_keep_nvext_token_data_for_the_monitor_to_refuse() {
    use crate::protocols::anthropic::types::AnthropicCreateMessageRequest;
    use crate::protocols::openai::responses::NvCreateResponse;

    let responses: NvCreateResponse = serde_json::from_value(
        json!({"model": "mock", "input": "hello", "nvext": {"token_data": [1, 2]}}),
    )
    .unwrap();
    let chat = NvCreateChatCompletionRequest::try_from(responses).unwrap();
    assert_eq!(super::caller_token_field(&chat), Some("nvext.token_data"));

    let messages: AnthropicCreateMessageRequest = serde_json::from_value(json!({
        "model": "mock", "max_tokens": 16,
        "messages": [{"role": "user", "content": "hello"}],
        "nvext": {"token_data": [1, 2]},
    }))
    .unwrap();
    let chat = NvCreateChatCompletionRequest::try_from(messages).unwrap();
    assert_eq!(super::caller_token_field(&chat), Some("nvext.token_data"));
}

#[test]
fn monitor_rules_refuse_renderers_that_replace_dynamos() {
    assert!(MonitorState::validate_chat_processor(false).is_ok());
    let err = MonitorState::validate_chat_processor(true).unwrap_err();
    assert!(err.to_string().contains("--dyn-chat-processor"), "{err}");
    assert!(MonitorState::validate_worker_input("kimi", false).is_ok());
    let err = MonitorState::validate_worker_input("kimi", true).unwrap_err();
    assert!(err.to_string().contains("ModelInput::Tokens"), "{err}");
}

#[test]
fn monitor_rules_refuse_the_batch_proxy_and_the_rl_router() {
    let state = || {
        MonitorState::from_rules(&parsed_rules(
            "[[rules]]\nmonitor='harm'\naction='log'\nblocking=false",
        ))
        .unwrap()
    };
    let batch = HttpService::builder()
        .batch_gateway_url(Some("http://batch".to_string()))
        .monitor_state(Some(state()))
        .build()
        .err()
        .expect("the batch proxy is not monitored");
    assert!(batch.to_string().contains("batch"), "{batch}");
    let rl = HttpService::builder()
        .enable_rl(true)
        .monitor_state(Some(state()))
        .build()
        .err()
        .expect("the RL router is not monitored");
    assert!(rl.to_string().contains("RL router"), "{rl}");
    assert!(MonitorState::validate_frontend_routes(false, false).is_ok());
}

#[tokio::test]
async fn http_transport_sends_bearer_token_and_maps_http_errors() {
    let seen: Arc<Mutex<Vec<(String, Option<String>, Value)>>> = Arc::default();
    let rec = seen.clone();
    let app = axum::Router::new().fallback(
        move |uri: Uri, headers: HeaderMap, Json(body): Json<Value>| {
            let rec = rec.clone();
            async move {
                let auth = headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                rec.lock().unwrap().push((uri.path().to_owned(), auth, body));
                (
                    StatusCode::OK,
                    Json(json!({"choices": [{"message": {"content": "{\"stop\": false, \"reason\": \"ok\"}"}}]})),
                )
            }
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let rules = parsed_rules(&format!(
        "[[rules]]\nmonitor='harm'\naction='stop'\n\
         [rules.judge]\nbase_url='http://{addr}/v1'\nmodel='m'\n\
         system_prompt='check'\napi_key_env='TEST_JUDGE_KEY'"
    ));
    let transport = HttpTransport::new(
        rules.rules[0].judge.as_ref().unwrap(),
        Some("secret-token".to_string()),
    )
    .unwrap();
    let resp = transport
        .send(json!({"model": "m", "messages": []}))
        .await
        .unwrap();
    assert!(resp["choices"].is_array());
    let recorded = seen.lock().unwrap();
    assert_eq!(recorded[0].0, "/v1/chat/completions");
    assert_eq!(recorded[0].1.as_deref(), Some("Bearer secret-token"));
}

#[test]
fn startup_refusals_reject_migration_and_missing_judge_key() {
    assert!(MonitorState::validate_startup_constraints(0).is_ok());
    let mig_err = MonitorState::validate_startup_constraints(1).unwrap_err();
    assert!(mig_err.to_string().contains("migration"), "{mig_err}");

    // Unset judge api_key_env fails startup in rules::registry.
    let missing_key_rules = parsed_rules(
        "[[rules]]\nmonitor='harm'\naction='stop'\n\
         [rules.judge]\nbase_url='http://judge/v1'\nmodel='m'\n\
         system_prompt='check'\napi_key_env='DYNAMO_TEST_UNSET_JUDGE_API_KEY_999'",
    );
    let Err(err) = rules::registry(&missing_key_rules) else {
        panic!("expected unset judge api_key_env to fail startup");
    };
    assert!(err.contains("DYNAMO_TEST_UNSET_JUDGE_API_KEY_999"), "{err}");

    // HttpService builder refuses migration_limit > 0 when monitor_state is set.
    let state = MonitorState::from_rules(&parsed_rules(
        "[[rules]]\nmonitor='harm'\naction='log'\nblocking=false",
    ))
    .unwrap();
    let build_err = HttpService::builder()
        .migration_limit(2)
        .monitor_state(Some(state))
        .build()
        .err()
        .expect("HttpService must refuse migration_limit > 0 with monitor rules");
    assert!(build_err.to_string().contains("migration"), "{build_err}");
}

#[tokio::test]
async fn non_monitored_model_routes_return_403_route_not_monitored() {
    let state = MonitorState::from_rules(&parsed_rules(
        "[[rules]]\nmonitor='harm'\naction='log'\nblocking=false",
    ))
    .unwrap();
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(true)
        .enable_embeddings_endpoints(true)
        .enable_responses_endpoints(true)
        .enable_anthropic_endpoints(true)
        .monitor_state(Some(state))
        .build()
        .unwrap();

    let app = service.router();

    for path in [
        "/v1/completions",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/classify",
        "/v1/pooling",
    ] {
        let req = axum::http::Request::post(path)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(r#"{"model":"mock","prompt":"hi"}"#))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{path}");
        let body = http_body_util::BodyExt::collect(resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains(ROUTE_NOT_MONITORED), "{path}: {text}");
    }

    // Health and /v1/models remain accessible (not 403).
    let health_resp = app
        .clone()
        .oneshot(
            axum::http::Request::get("/health")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_ne!(health_resp.status(), StatusCode::FORBIDDEN);

    // Monitored routes (/v1/chat/completions, /v1/responses, /v1/messages) are NOT blocked with 403.
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        let req = axum::http::Request::post(path)
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .body(axum::body::Body::from(r#"{"model":"mock"}"#))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_ne!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "{path} must remain monitored, not 403"
        );
    }
}

#[tokio::test]
async fn detokenizer_passes_zero_token_monitoring_chunk_without_dropping() {
    use crate::backend::Backend;
    use crate::protocols::common::{
        OutputOptions, SamplingOptions, StopConditions,
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
    };
    use crate::tokenizers::{Tokenizer, traits::Tokenizer as TokenizerTrait};
    use dynamo_runtime::pipeline::{Operator, ServerStreamingEngine};

    struct TinyTokenizer;
    impl crate::tokenizers::traits::Encoder for TinyTokenizer {
        fn encode(&self, _input: &str) -> anyhow::Result<crate::tokenizers::Encoding> {
            Ok(crate::tokenizers::Encoding::Sp(vec![1]))
        }
        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<crate::tokenizers::Encoding>> {
            Ok(vec![crate::tokenizers::Encoding::Sp(vec![1])])
        }
    }
    impl crate::tokenizers::traits::Decoder for TinyTokenizer {
        fn decode(
            &self,
            token_ids: &[u32],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<crate::tokenizers::traits::DecodeResult> {
            let text: String = token_ids
                .iter()
                .map(|id| match id {
                    1 => "hello",
                    2 => " world",
                    _ => "",
                })
                .collect();
            Ok(crate::tokenizers::traits::DecodeResult::Complete(text))
        }
    }
    impl TokenizerTrait for TinyTokenizer {}

    struct ZeroTokenMonitoringEngine;
    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for ZeroTokenMonitoringEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let ctx = request.context();
            let outputs = vec![
                // Step 0: zero tokens (t0 held), prompt monitoring in engine_data.
                Annotated::from_data(LLMEngineOutput {
                    index: Some(0),
                    token_ids: vec![],
                    engine_data: Some(Box::new(json!({
                        "monitoring": {
                            "probes": [{"name": "harm", "monitor_id": "m1", "version": 1}],
                            "prompt_token_count": 4,
                            "events": {"harm": 0.2}
                        }
                    }))),
                    ..Default::default()
                }),
                // Step 1: t0 emitted with score + EOS finish.
                Annotated::from_data(LLMEngineOutput {
                    index: Some(0),
                    token_ids: vec![1, 99],
                    finish_reason: Some(common::FinishReason::EoS),
                    engine_data: Some(Box::new(json!({
                        "monitoring": {"events": {"harm": 0.95}}
                    }))),
                    ..Default::default()
                }),
            ];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(outputs)),
                ctx,
            ))
        }
    }

    let backend = Backend::from_tokenizer(Tokenizer::from(
        Arc::new(TinyTokenizer) as Arc<dyn TokenizerTrait>
    ));
    let request = PreprocessedRequest::builder()
        .model("mock".to_string())
        .token_ids(vec![10, 11, 12, 13])
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .unwrap();
    let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
        Arc::new(ZeroTokenMonitoringEngine);

    let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
        .await
        .unwrap();
    let outputs: Vec<_> = stream.collect().await;

    assert_eq!(
        outputs.len(),
        2,
        "zero-token monitoring chunk must not be dropped"
    );
    let first = outputs[0].data.as_ref().unwrap();
    assert!(first.token_ids.is_empty());
    assert_eq!(
        first.engine_data.as_deref().unwrap()["monitoring"]["prompt_token_count"],
        json!(4)
    );
    let second = outputs[1].data.as_ref().unwrap();
    assert_eq!(second.text.as_deref(), Some("hello"));
    assert_eq!(
        second.engine_data.as_deref().unwrap()["monitoring"]["events"]["harm"],
        json!(0.95)
    );
}
