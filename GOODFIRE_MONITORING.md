# Goodfire Probe Monitoring on Dynamo

Dynamo runs Goodfire probe monitoring across both aggregated and disaggregated
(Prefill/Decode) SGLang and vLLM workers.

- **Python workers (`dynamo.sglang`, `dynamo.vllm`)** load probes and MMP config
  with `goodfire-inference`, evaluate `ChoiceMonitor.step`, and attach the MMP
  object on `engine_data.monitoring`.
- **Rust frontend (`dynamo.frontend`, `lib/llm/src/monitor`)** loads
  `--monitor-rules` with `goodfire-monitor`, strips `engine_data.monitoring`
  before `nvext.engine_data`, runs `MonitorSession<OpenAiChat>` on Dynamo's
  internal chat stream, calls LLM judges when configured, cancels generation on
  a `stop` action (`finish_reason: "content_filter"`), and strips all internal
  monitoring metadata before replying to clients.

The frontend requests `extra_args.monitoring.events_only = true` internally.
Workers omit raw per-token `scores` from that transport, retaining event values,
first-segment metadata and `{}` on quiet segments. Rule evaluation and
`expose_scores` both consume monitor events. Older workers can still send full
MMP; requests without `events_only` retain full reporting. This is not a client
flag and does not change standalone SGLang's MMP response format.

Workers normally hold a trailing token until its probe row arrives or generation
finishes. With `events_only` on aggregated SGLang, if all selected monitors
check only the prompt, the worker releases tokens once prompt evaluation
completes. The frontend still applies its configured hold and decision rules.

## Launch

### 1. Frontend

Pass `--monitor-rules` (or set `DYN_MONITOR_RULES`) to enable monitoring. It
accepts a local `rules.toml` file, a local pack directory, or a Hugging Face
repo spec (`org/repo[@rev][:subpath]`, defaulting to `rules.toml`) such as
`Goodfire/Kimi-K3.1-monitors`:

```bash
python3 -m dynamo.frontend \
  --http-port 8000 \
  --enable-anthropic-api \
  --monitor-rules Goodfire/Kimi-K3.1-monitors
```

See [goodfire-monitor/README.md](https://github.com/goodfire-ai/goodfire-monitor/blob/main/README.md)
for the full `rules.toml` schema (`[session]`, shared `[judge]` defaults,
unified `[[rules]]`, `expose_scores`, `expose_decisions`,
`content_filter_message`).

### 2. Workers

Pass `--probe-manifest` and `--mmp-config` to each SGLang or vLLM worker. Both
flags accept a local TOML file, a local pack directory, or a Hugging Face repo
spec such as `Goodfire/Kimi-K3.1-monitors` (set `event_threshold = -1e9` in
`mmp.toml` so `rules.toml` owns operating thresholds):

```bash
# SGLang worker
python3 -m dynamo.sglang \
  --model-path MODEL_PATH \
  --probe-manifest Goodfire/Kimi-K3.1-monitors \
  --mmp-config Goodfire/Kimi-K3.1-monitors

# vLLM worker
python3 -m dynamo.vllm \
  --model MODEL_PATH \
  --probe-manifest Goodfire/Kimi-K3.1-monitors \
  --mmp-config Goodfire/Kimi-K3.1-monitors
```

## Monitored Routes and Limits

- **Monitored endpoints:** `/v1/chat/completions`, `/v1/responses`, and
  `/v1/messages` (all flow through Dynamo's internal chat stream before format
  conversion and non-streaming aggregation).
- **Unmonitored model routes:** When `--monitor-rules` is set, all other model
  routes (such as `/v1/completions` and `/v1/embeddings`) return HTTP `403` with
  error code `route_not_monitored`. Health and model-listing endpoints pass
  through.
- **Disaggregated prefill/decode (PD):** Supported for both SGLang and vLLM
  workers. Prefill evaluates prompt monitors and hands off fold state plus
  `prompt_events` / `fired` (`MetadataBuffers` on SGLang,
  `kv_transfer_params["goodfire_probe"]` on vLLM across NIXL, Mooncake, and
  LMCache). Decode restores fold state, runs output monitoring, and strips
  `goodfire_probe` before client responses leave the worker.
- **Startup and request constraints:** With `--monitor-rules`, request
  migration (`--migration-limit > 0`), `--batch-gateway-url`, the RL router
  (`DYN_ENABLE_RL`), `--kserve-grpc-server` and a `--dyn-chat-processor` other
  than `dynamo` fail startup, and a chat model whose workers take text
  (`--use-sglang-tokenizer`, `--use-vllm-tokenizer`) is not registered, because
  each reaches workers around the monitor or replaces Dynamo's renderer. Monitored requests require `n = 1` and
  drop any client-supplied `requested_monitors`. A request carrying
  `nvext.token_data`, a field outside goodfire-monitor's `chat::CHAT_FIELDS`
  (such as `stop_token_ids`, `allowed_token_ids`, `vllm_xargs` or
  `guided_regex`), or a `chat_template_kwargs` key other than the thinking
  controls, is refused with 400. Keys set by `--default-chat-template-kwargs`
  are operator config and are not checked.
- **Control tokens in request text:** control-token spellings typed in request
  text (such as `<|im_end|>` for Qwen or `<|user|>` for GLM) render as ordinary
  text, so only the template's own markers become control tokens. Kimi K3 gets
  this from its native renderer; chat templates get it from `dynamo-renderer`
  10.4.2, with the markers that GLM-5 lists only in `tokenizer.json`.

## Client-Visible Fields

Raw `monitoring` objects and `goodfire_probe` transfer payloads never reach
clients. Two opt-in fields in `rules.toml` expose monitoring metadata:

- `expose_scores = true`: adds `choices[0].delta.monitor_scores` on streamed
  deltas and `choices[0].monitor_scores` on the finished choice.
- `expose_decisions = true`: adds `choices[0].monitor_decisions` on the finished
  choice as `[{"rule": N, "monitor": "...", "action": "stop" | "log"}]` for each
  confirmed firing rule (probe-only or judge-confirmed, 1-based rule index, no
  numeric score). Probe false positives cleared by a judge emit nothing.
