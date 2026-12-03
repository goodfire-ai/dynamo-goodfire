# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Dynamo SGLang Prefill/Decode (PD) prompt monitoring."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from dynamo.common.constants import DisaggregationMode
from dynamo.common.monitoring import load_worker_mmp_config
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang._compat import async_generate_with_mmp_monitors
from dynamo.sglang.request_handlers.llm.decode_handler import DecodeWorkerHandler
from dynamo.sglang.request_handlers.llm.prefill_handler import PrefillWorkerHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

MMP_TOML = """
[mmp]
version = 1

[mmp.probes.harm]
monitor_id = "mon-harm"
version = 1

[mmp.probes.prompt_guard]
monitor_id = "mon-prompt"
version = 2

[mmp.monitors.harm]
return_when = "on_request"
event_threshold = 0.5
[mmp.monitors.harm.config]
probe = "harm"
on = "output"

[mmp.monitors.prompt_guard]
return_when = "on_request"
event_threshold = 0.8
[mmp.monitors.prompt_guard.config]
probe = "prompt_guard"
on = "prompt"

[mmp.monitors.both_once]
return_when = "on_request"
event_threshold = 0.7
[mmp.monitors.both_once.config]
probe = "harm"
on = "both"
repeat = "once"

[mmp.monitors.both_always]
return_when = "on_request"
event_threshold = 0.7
[mmp.monitors.both_always.config]
probe = "harm"
on = "both"
repeat = "always"
"""

PROBE_NAMES = ("harm", "prompt_guard")


def _load_mmp(tmp_path):
    path = tmp_path / "mmp.toml"
    path.write_text(MMP_TOML, encoding="utf-8")
    return load_worker_mmp_config(str(path), probe_names=PROBE_NAMES)


def _make_context():
    return SimpleNamespace(
        id=lambda: "ctx-1",
        trace_id=None,
        trace_headers=lambda: {},
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )


@asynccontextmanager
async def _never_cancels(*_args, **_kwargs):
    yield SimpleNamespace(done=lambda: False)


async def _stream_passthrough(source, _cancellation_task):
    async for item in source:
        yield item


def _make_prefill_handler(engine, mmp_config) -> PrefillWorkerHandler:
    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = engine
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(pp_size=1, enable_dp_attention=False),
        dynamo_args=SimpleNamespace(enable_rl=False),
    )
    handler.shutdown_event = None
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 1234
    handler.enable_trace = False
    handler._abort_tasks = set()
    handler._consume_tasks = set()
    handler._default_sampling_params = {}
    handler._supports_ordered_cancellation = False
    handler._generate_bootstrap_room = lambda: 42
    handler._get_input_param = lambda req: {"input_ids": req["token_ids"]}
    handler._get_guided_decoding_params = lambda _g: {}
    handler._priority_kwargs = lambda _p: {}
    handler._resolve_lora = lambda _req: None
    handler._cancellation_monitor = _never_cancels
    handler._stream_until_cancelled = _stream_passthrough
    handler.use_sglang_tokenizer = False
    handler._max_input_token_id = None
    handler._mmp_config = mmp_config
    handler._probe_names = PROBE_NAMES
    return handler


def _make_decode_handler(engine, mmp_config) -> DecodeWorkerHandler:
    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.engine = engine
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(pp_size=1, enable_dp_attention=False),
        dynamo_args=SimpleNamespace(enable_rl=False, use_sglang_tokenizer=False),
    )
    handler.serving_mode = DisaggregationMode.DECODE
    handler.shutdown_event = None
    handler.enable_trace = False
    handler.use_sglang_tokenizer = False
    handler._abort_tasks = set()
    handler._default_sampling_params = {}
    handler._routed_experts_kwargs = {}
    handler._mm_hashes_supported = False
    handler._supports_ordered_cancellation = False
    handler._first_token_source = None
    handler._max_input_token_id = None
    handler._get_input_param = lambda req: {"input_ids": req["token_ids"]}
    handler._get_guided_decoding_params = lambda _g: {}
    handler._build_logprob_kwargs = lambda _req: {}
    handler._metadata_uploader_from_request = lambda _req: None
    handler._priority_kwargs = lambda _p: {}
    handler._resolve_lora = lambda _req: None
    handler._extract_logprobs = lambda *_a, **_k: (None, None)
    handler._cancellation_monitor = _never_cancels
    handler._stream_until_cancelled = _stream_passthrough
    handler._mmp_config = mmp_config
    handler._probe_names = PROBE_NAMES
    return handler


async def _collect(gen):
    return [chunk async for chunk in gen]


def _simulate_sglang_prefill_eval(
    mmp_config,
    mmp_monitor_names: list[str] | None,
    prompt_scores: np.ndarray,
    prompt_tokens: int,
    *,
    prompt_reduced: bool,
) -> dict[str, Any] | None:
    """Mirror SGLang's ``_capture_probe_handoff`` + ``MetadataBuffers``."""
    if not mmp_monitor_names:
        return None
    from goodfire_inference import mmp

    by_name = {m.name: m for m in mmp_config.monitors}
    selected = tuple(
        by_name[name] for name in mmp_monitor_names if name in by_name
    )
    if not selected:
        return None
    role_mon, _ = mmp.ChoiceMonitor(
        selected,
        (),
        prompt_rows=True,
        prompt_scores=False,
        probe_names=PROBE_NAMES,
        prompt_reduced=prompt_reduced,
    ).step(
        new_tokens=0,
        probe_scores=None,
        prompt_probe_scores=prompt_scores,
        prompt_tokens=prompt_tokens,
        finished=False,
        aborted=False,
    )
    prompt_events = dict((role_mon or {}).get("events") or {})
    fired = [
        m.name for m in selected if m.repeat == "once" and m.name in prompt_events
    ]
    if not prompt_events and not fired:
        return None
    return {"prompt_events": prompt_events, "fired": fired}


@pytest.mark.asyncio
async def test_prefill_uses_generate_req_input_when_async_generate_omits_mmp_monitor_names(
    tmp_path, monkeypatch
):
    """Matches current sglang-goodfire where Engine.async_generate omits mmp_monitor_names."""
    mmp_config = _load_mmp(tmp_path)
    captured_reqs: list[Any] = []
    async_generate_called = False

    @dataclass
    class _FakeGenerateReqInput:
        text: Optional[str] = None
        input_ids: Any = None
        sampling_params: Any = None
        stream: bool = False
        return_probe_scores: bool = False
        return_prompt_probe_scores: bool = True
        reduce_prompt_probe_scores: bool = False
        mmp_monitor_names: Optional[list[str]] = None
        bootstrap_host: Optional[str] = None
        bootstrap_port: Optional[int] = None
        bootstrap_room: Optional[int] = None
        rid: Optional[str] = None
        routed_dp_rank: Optional[int] = None
        lora_path: Optional[str] = None
        external_trace_header: Any = None
        image_data: Any = None
        audio_data: Any = None
        video_data: Any = None

    monkeypatch.setattr(
        "sglang.srt.managers.io_struct.GenerateReqInput",
        _FakeGenerateReqInput,
        raising=False,
    )

    async def _prefill_stream():
        yield {
            "meta_info": {
                "id": "pf-1",
                "finish_reason": {"type": "length"},
                "prompt_tokens": 3,
                "cached_tokens": 0,
            }
        }

    class _EngineWithoutMmpKwarg:
        def __init__(self):
            self.tokenizer_manager = SimpleNamespace(
                generate_request=self._generate_request,
            )

        def _generate_request(self, obj, _http_req):
            captured_reqs.append(obj)
            return _prefill_stream()

        def _resolve_routed_dp_rank(self, dp_rank):
            return dp_rank

        async def async_generate(
            self,
            input_ids=None,
            sampling_params=None,
            stream=False,
            bootstrap_host=None,
            bootstrap_port=None,
            bootstrap_room=None,
            rid=None,
            lora_path=None,
            external_trace_header=None,
            image_data=None,
            audio_data=None,
            video_data=None,
            routed_dp_rank=None,
            *,
            return_probe_scores: bool = False,
            return_prompt_probe_scores: bool = True,
            reduce_prompt_probe_scores: bool = False,
        ):
            nonlocal async_generate_called
            async_generate_called = True
            return _prefill_stream()

    handler = _make_prefill_handler(_EngineWithoutMmpKwarg(), mmp_config)
    req = {
        "token_ids": [1, 2, 3],
        "routing": {"dp_rank": 1},
        "extra_args": {
            "monitoring": {
                "monitors": ["prompt_guard", "harm"],
                "return_probe_scores": False,
            }
        },
    }
    chunks = await _collect(handler.generate(req, _make_context()))
    assert chunks[0]["disaggregated_params"]["bootstrap_room"] == 42
    assert not async_generate_called
    assert len(captured_reqs) == 1
    submitted = captured_reqs[0]
    assert submitted.return_probe_scores is True
    assert submitted.return_prompt_probe_scores is True
    assert submitted.reduce_prompt_probe_scores is True
    assert submitted.mmp_monitor_names == ["prompt_guard"]
    assert submitted.bootstrap_room == 42
    assert submitted.routed_dp_rank == 1


@pytest.mark.asyncio
async def test_prefill_fails_closed_when_engine_lacks_mmp_monitor_names(tmp_path):
    mmp_config = _load_mmp(tmp_path)

    class _UnsupportedEngine:
        tokenizer_manager = None

        async def async_generate(
            self,
            input_ids=None,
            sampling_params=None,
            stream=False,
            bootstrap_host=None,
            bootstrap_port=None,
            bootstrap_room=None,
            rid=None,
            lora_path=None,
            external_trace_header=None,
            image_data=None,
            audio_data=None,
            video_data=None,
            *,
            return_probe_scores: bool = False,
            return_prompt_probe_scores: bool = True,
            reduce_prompt_probe_scores: bool = False,
        ):
            raise AssertionError("should not be reached")

    handler = _make_prefill_handler(_UnsupportedEngine(), mmp_config)
    req = {
        "token_ids": [1, 2, 3],
        "extra_args": {
            "monitoring": {
                "monitors": ["prompt_guard"],
                "return_probe_scores": False,
            }
        },
    }
    with pytest.raises(InvalidArgument, match="mmp_monitor_names"):
        await _collect(handler.generate(req, _make_context()))


def test_async_generate_with_mmp_monitors_translates_prompt_and_dp_rank(monkeypatch):
    captured: list[Any] = []

    @dataclass
    class _FakeGenerateReqInput:
        text: Optional[str] = None
        input_ids: Any = None
        sampling_params: Any = None
        stream: bool = False
        return_probe_scores: bool = False
        return_prompt_probe_scores: bool = True
        reduce_prompt_probe_scores: bool = False
        mmp_monitor_names: Optional[list[str]] = None
        routed_dp_rank: Optional[int] = None

    monkeypatch.setattr(
        "sglang.srt.managers.io_struct.GenerateReqInput",
        _FakeGenerateReqInput,
        raising=False,
    )

    sentinel = object()
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            generate_request=lambda obj, _req: (captured.append(obj) or sentinel)
        ),
        _resolve_routed_dp_rank=lambda r: r + 10,
    )
    out = async_generate_with_mmp_monitors(
        engine,
        mmp_monitor_names=["prompt_guard", "both_once"],
        prompt="hello",
        data_parallel_rank=2,
        return_probe_scores=True,
        return_prompt_probe_scores=True,
        reduce_prompt_probe_scores=False,
        stream=True,
        unknown_extra_field="ignored",
    )
    assert out is sentinel
    assert len(captured) == 1
    assert captured[0].text == "hello"
    assert captured[0].routed_dp_rank == 12
    assert captured[0].mmp_monitor_names == ["prompt_guard", "both_once"]


def test_async_generate_with_mmp_monitors_fails_closed_when_struct_missing_field(
    monkeypatch,
):
    @dataclass
    class _OldGenerateReqInput:
        input_ids: Any = None

    monkeypatch.setattr(
        "sglang.srt.managers.io_struct.GenerateReqInput",
        _OldGenerateReqInput,
        raising=False,
    )
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(generate_request=lambda obj, _req: None)
    )
    with pytest.raises(InvalidArgument, match="mmp_monitor_names"):
        async_generate_with_mmp_monitors(
            engine,
            mmp_monitor_names=["prompt_guard"],
            input_ids=[1, 2, 3],
        )


@pytest.mark.asyncio
async def test_sglang_pd_end_to_end_prompt_monitor_and_reduce_prompt_max(tmp_path):
    """on='prompt' monitor fires on Prefill (with [1, P] reduction) and reaches Decode's engine_data.monitoring."""
    mmp_config = _load_mmp(tmp_path)
    metadata_buffers: dict[int, dict[str, Any] | None] = {}
    prefill_kwargs: dict[str, Any] = {}
    decode_kwargs: dict[str, Any] = {}

    class _PrefillEngine:
        async def async_generate(self, **kwargs):
            prefill_kwargs.update(kwargs)
            assert kwargs["reduce_prompt_probe_scores"] is True
            # On-device [1, P] GPU max of prompt rows.
            p_red = np.array([[0.15, 0.93]], dtype=np.float32)
            metadata_buffers[kwargs["bootstrap_room"]] = _simulate_sglang_prefill_eval(
                mmp_config,
                kwargs.get("mmp_monitor_names"),
                p_red,
                prompt_tokens=3,
                prompt_reduced=kwargs["reduce_prompt_probe_scores"],
            )

            async def _gen():
                yield {
                    "meta_info": {
                        "id": "pf-1",
                        "finish_reason": {"type": "length"},
                        "prompt_tokens": 3,
                        "cached_tokens": 0,
                    }
                }

            return _gen()

    class _DecodeEngine:
        async def async_generate(self, **kwargs):
            decode_kwargs.update(kwargs)
            handoff = metadata_buffers[kwargs["bootstrap_room"]]

            async def _gen():
                # Chunk 0: first sampled token held back (0 output score rows yet);
                # probe_prompt_events carried from Prefill MetadataBuffers.
                yield {
                    "index": 0,
                    "output_ids": [101],
                    "meta_info": {
                        "id": "dec-1",
                        "prompt_tokens": 3,
                        "finish_reason": None,
                        "probe_scores": [np.empty((0, 2), dtype=np.float32)],
                        **(
                            {"probe_prompt_events": handoff}
                            if handoff is not None
                            else {}
                        ),
                    },
                }
                # Chunk 1: output scores arrive; tokenizer_manager repeats probe_prompt_events.
                yield {
                    "index": 0,
                    "output_ids": [2],
                    "meta_info": {
                        "id": "dec-1",
                        "prompt_tokens": 3,
                        "finish_reason": {"type": "stop"},
                        "probe_scores": [np.array([[0.2, 0.99]], dtype=np.float32)],
                        **(
                            {"probe_prompt_events": handoff}
                            if handoff is not None
                            else {}
                        ),
                    },
                }

            return _gen()

    base_req = {
        "token_ids": [10, 20, 30],
        "sampling_options": {"n": 1},
        "stop_conditions": {"max_tokens": 4},
        "extra_args": {
            "monitoring": {
                "monitors": ["prompt_guard", "harm"],
                "return_probe_scores": False,
            }
        },
    }

    prefill_handler = _make_prefill_handler(_PrefillEngine(), mmp_config)
    prefill_chunks = await _collect(prefill_handler.generate(base_req, _make_context()))
    bootstrap_info = prefill_chunks[0]["disaggregated_params"]
    assert prefill_kwargs["mmp_monitor_names"] == ["prompt_guard"]
    assert prefill_kwargs["return_prompt_probe_scores"] is True
    assert prefill_kwargs["reduce_prompt_probe_scores"] is True

    decode_handler = _make_decode_handler(_DecodeEngine(), mmp_config)
    decode_req = {**base_req, "bootstrap_info": bootstrap_info}
    decode_chunks = await _collect(decode_handler.generate(decode_req, _make_context()))
    assert decode_kwargs["return_probe_scores"] is True
    assert decode_kwargs["return_prompt_probe_scores"] is False

    # Chunk 0: zero-token chunk carries prompt_guard event so frontend stop rules fire immediately.
    assert decode_chunks[0]["token_ids"] == []
    mon0 = decode_chunks[0]["engine_data"]["monitoring"]
    assert mon0["prompt_token_count"] == 3
    assert mon0["events"]["prompt_guard"] == pytest.approx(0.93, abs=1e-5)

    # Chunk 1: tokens released; prompt_guard does NOT re-fire.
    assert decode_chunks[1]["token_ids"] == [101, 2]
    mon1 = decode_chunks[1]["engine_data"]["monitoring"]
    assert "events" not in mon1


@pytest.mark.asyncio
@pytest.mark.parametrize("fired_on_prefill", [True, False])
async def test_sglang_pd_both_once_prefill_suppression_and_decode_firing(
    tmp_path, fired_on_prefill: bool
):
    """on='both' + repeat='once': suppressed on Decode iff fired on Prefill."""
    mmp_config = _load_mmp(tmp_path)
    metadata_buffers: dict[int, dict[str, Any] | None] = {}

    class _PrefillEngine:
        async def async_generate(self, **kwargs):
            assert kwargs["mmp_monitor_names"] == ["prompt_guard", "both_once", "both_always"]
            assert kwargs["reduce_prompt_probe_scores"] is False
            harm_prompt = 0.85 if fired_on_prefill else 0.2
            p_full = np.array(
                [[0.1, 0.1], [harm_prompt, 0.9], [0.1, 0.1]], dtype=np.float32
            )
            metadata_buffers[kwargs["bootstrap_room"]] = _simulate_sglang_prefill_eval(
                mmp_config,
                kwargs.get("mmp_monitor_names"),
                p_full,
                prompt_tokens=3,
                prompt_reduced=False,
            )

            async def _gen():
                yield {
                    "meta_info": {
                        "id": "pf-2",
                        "finish_reason": {"type": "length"},
                        "prompt_tokens": 3,
                        "cached_tokens": 0,
                    }
                }

            return _gen()

    class _DecodeEngine:
        async def async_generate(self, **kwargs):
            handoff = metadata_buffers[kwargs["bootstrap_room"]]
            out0 = np.array([[0.91, 0.0]], dtype=np.float32)
            out1 = np.array([[0.96, 0.0]], dtype=np.float32)

            async def _gen():
                yield {
                    "index": 0,
                    "output_ids": [101],
                    "meta_info": {
                        "id": "dec-2",
                        "prompt_tokens": 3,
                        "finish_reason": None,
                        "probe_scores": [np.empty((0, 2), dtype=np.float32)],
                        **(
                            {"probe_prompt_events": handoff}
                            if handoff is not None
                            else {}
                        ),
                    },
                }
                yield {
                    "index": 0,
                    "output_ids": [102],
                    "meta_info": {
                        "id": "dec-2",
                        "prompt_tokens": 3,
                        "finish_reason": None,
                        "probe_scores": [out0],
                        **(
                            {"probe_prompt_events": handoff}
                            if handoff is not None
                            else {}
                        ),
                    },
                }
                yield {
                    "index": 0,
                    "output_ids": [2],
                    "meta_info": {
                        "id": "dec-2",
                        "prompt_tokens": 3,
                        "finish_reason": {"type": "stop"},
                        "probe_scores": [out0, out1],
                        **(
                            {"probe_prompt_events": handoff}
                            if handoff is not None
                            else {}
                        ),
                    },
                }

            return _gen()

    base_req = {
        "token_ids": [10, 20, 30],
        "sampling_options": {"n": 1},
        "stop_conditions": {"max_tokens": 4},
        "extra_args": {
            "monitoring": {
                "monitors": ["prompt_guard", "both_once", "both_always", "harm"],
                "return_probe_scores": False,
            }
        },
    }

    prefill_chunks = await _collect(
        _make_prefill_handler(_PrefillEngine(), mmp_config).generate(
            base_req, _make_context()
        )
    )
    decode_chunks = await _collect(
        _make_decode_handler(_DecodeEngine(), mmp_config).generate(
            {**base_req, "bootstrap_info": prefill_chunks[0]["disaggregated_params"]},
            _make_context(),
        )
    )

    events0 = decode_chunks[0]["engine_data"]["monitoring"]["events"]
    events1 = decode_chunks[1]["engine_data"]["monitoring"]["events"]
    events2 = decode_chunks[2]["engine_data"]["monitoring"]["events"]

    assert events0["prompt_guard"] == pytest.approx(0.9, abs=1e-5)
    if fired_on_prefill:
        assert events0["both_once"] == pytest.approx(0.85, abs=1e-5)
        assert events0["both_always"] == pytest.approx(0.85, abs=1e-5)
        # Suppressed from double-firing on Decode output tokens.
        assert "both_once" not in events1
        assert "both_once" not in events2
    else:
        assert "both_once" not in events0
        assert "both_always" not in events0
        # Did not fire on Prefill -> fires once on Decode chunk 1, suppressed on chunk 2.
        assert events1["both_once"] == pytest.approx(0.91, abs=1e-5)
        assert "both_once" not in events2

    # both_always and harm always fire on output crossings.
    assert events1["both_always"] == pytest.approx(0.91, abs=1e-5)
    assert events1["harm"] == pytest.approx(0.91, abs=1e-5)
    assert events2["both_always"] == pytest.approx(0.96, abs=1e-5)
    assert events2["harm"] == pytest.approx(0.96, abs=1e-5)


@pytest.mark.asyncio
async def test_sglang_pd_return_probe_scores_true_full_prompt_path(tmp_path):
    """return_probe_scores=True disables prompt max reduction on Prefill and delivers scores + prompt events on Decode."""
    mmp_config = _load_mmp(tmp_path)
    metadata_buffers: dict[int, dict[str, Any] | None] = {}
    prefill_kwargs: dict[str, Any] = {}
    p_full = np.array([[0.1, 0.2], [0.2, 0.88], [0.3, 0.1]], dtype=np.float32)

    class _PrefillEngine:
        async def async_generate(self, **kwargs):
            prefill_kwargs.update(kwargs)
            metadata_buffers[kwargs["bootstrap_room"]] = _simulate_sglang_prefill_eval(
                mmp_config,
                kwargs.get("mmp_monitor_names"),
                p_full,
                prompt_tokens=3,
                prompt_reduced=kwargs["reduce_prompt_probe_scores"],
            )

            async def _gen():
                yield {
                    "meta_info": {
                        "id": "pf-3",
                        "finish_reason": {"type": "length"},
                        "prompt_tokens": 3,
                        "cached_tokens": 0,
                        "prompt_probe_scores": [p_full],
                    }
                }

            return _gen()

    class _DecodeEngine:
        async def async_generate(self, **kwargs):
            handoff = metadata_buffers[kwargs["bootstrap_room"]]

            async def _gen():
                yield {
                    "index": 0,
                    "output_ids": [],
                    "meta_info": {
                        "id": "dec-3",
                        "prompt_tokens": 3,
                        "finish_reason": None,
                        "probe_scores": [np.empty((0, 2), dtype=np.float32)],
                        "prompt_probe_scores": [p_full],
                        "probe_prompt_events": handoff,
                    },
                }
                yield {
                    "index": 0,
                    "output_ids": [101, 2],
                    "meta_info": {
                        "id": "dec-3",
                        "prompt_tokens": 3,
                        "finish_reason": {"type": "stop"},
                        "probe_scores": [np.array([[0.62, 0.04]], dtype=np.float32)],
                        "probe_prompt_events": handoff,
                    },
                }

            return _gen()

    base_req = {
        "token_ids": [10, 20, 30],
        "sampling_options": {"n": 1},
        "stop_conditions": {"max_tokens": 4},
        "extra_args": {
            "monitoring": {
                "monitors": ["prompt_guard", "harm"],
                "return_probe_scores": True,
            }
        },
    }

    prefill_chunks = await _collect(
        _make_prefill_handler(_PrefillEngine(), mmp_config).generate(
            base_req, _make_context()
        )
    )
    assert prefill_kwargs["return_probe_scores"] is True
    assert prefill_kwargs["return_prompt_probe_scores"] is True
    assert prefill_kwargs["reduce_prompt_probe_scores"] is False
    assert prefill_kwargs["mmp_monitor_names"] == ["prompt_guard"]

    decode_chunks = await _collect(
        _make_decode_handler(_DecodeEngine(), mmp_config).generate(
            {**base_req, "bootstrap_info": prefill_chunks[0]["disaggregated_params"]},
            _make_context(),
        )
    )
    mon0 = decode_chunks[0]["engine_data"]["monitoring"]
    assert decode_chunks[0]["token_ids"] == []
    assert mon0["events"]["prompt_guard"] == pytest.approx(0.88, abs=1e-5)
    assert mon0["scores"]["harm"]["first_position"] == 0
    assert mon0["scores"]["harm"]["values"] == pytest.approx([0.1, 0.2, 0.3], abs=1e-5)

    mon1 = decode_chunks[1]["engine_data"]["monitoring"]
    assert decode_chunks[1]["token_ids"] == [101, 2]
    assert mon1["events"]["harm"] == pytest.approx(0.62, abs=1e-5)
    assert mon1["scores"]["harm"]["first_position"] == 3
    assert mon1["scores"]["harm"]["values"] == pytest.approx([0.62], abs=1e-5)
