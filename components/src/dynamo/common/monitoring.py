# SPDX-License-Identifier: Apache-2.0

"""Shared worker-side Model Monitoring Protocol (MMP) integration for Dynamo.

Used by both the SGLang and vLLM decode handlers:

- At startup, reads ``--mmp-config`` with ``goodfire_inference.mmp.load_mmp_config``
  and validates it against the installed probe manifest via
  ``validate_reported_probes``.
- Per request carrying ``extra_args.monitoring``, calls ``select_monitors`` and
  ``needs_prompt_scores``, refuses ``n > 1``, and instantiates one
  ``ChoiceMonitor``.
- On each engine output, extracts delta probe rows (slicing cumulative lists for
  SGLang and passing through delta rows for vLLM), evaluates
  ``ChoiceMonitor.step(...)``, and returns the released tokens and MMP dict
  to attach under ``engine_data["monitoring"]``.

``goodfire_inference`` is imported lazily so workers running without
``--mmp-config`` require no monitoring dependency.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

MMP_VERSION = 1

_MONITORING_KEY = "monitoring"
GOODFIRE_PROBE_KEY = "goodfire_probe"


def _load_mmp_module() -> Any:
    from goodfire_inference import mmp

    if mmp.MMP_VERSION != MMP_VERSION:
        raise ImportError(
            f"goodfire-inference implements mmp version {mmp.MMP_VERSION}; "
            f"this worker expects version {MMP_VERSION}"
        )
    return mmp


def _manifest_probe_names(probe_manifest_path: str) -> tuple[str, ...]:
    import goodfire_inference

    metadata = goodfire_inference.probe_manifest_metadata(probe_manifest_path)
    return metadata.identity.names


def _engine_probe_names(engine: Any) -> tuple[str, ...] | None:
    """Extract ordered probe names from a loaded engine/pack if exposed."""
    if engine is None:
        return None
    for obj in (engine, getattr(engine, "tokenizer_manager", None)):
        if obj is None:
            continue
        names = getattr(obj, "probe_names", None)
        if names and isinstance(names, (tuple, list)) and all(
            isinstance(n, str) for n in names
        ):
            return tuple(names)
        for attr in ("probe_identity", "probe_pack"):
            holder = getattr(obj, attr, None)
            identity = getattr(holder, "identity", holder)
            id_names = getattr(identity, "names", None)
            if id_names and isinstance(id_names, (tuple, list)) and all(
                isinstance(n, str) for n in id_names
            ):
                return tuple(id_names)
    return None


def resolve_worker_probe_names(
    probe_manifest_path: str | None,
    *,
    engine: Any = None,
) -> tuple[str, ...] | None:
    """Return ordered probe names from ``engine`` or ``probe_manifest_path``."""
    names = _engine_probe_names(engine)
    if names is not None:
        return names
    if probe_manifest_path:
        return _manifest_probe_names(probe_manifest_path)
    return None


def load_worker_mmp_config(
    mmp_config_path: str | None,
    probe_manifest_path: str | None = None,
    *,
    probe_names: Iterable[str] | None = None,
) -> Any | None:
    """Load ``--mmp-config`` and validate it against the installed probe manifest.

    Returns ``None`` when ``mmp_config_path`` is unset.
    """
    if mmp_config_path is None:
        return None
    mmp = _load_mmp_module()
    config = mmp.load_mmp_config(mmp_config_path)
    if probe_names is None:
        if not probe_manifest_path:
            raise ValueError(
                "--mmp-config requires --probe-manifest to validate reported probes"
            )
        probe_names = _manifest_probe_names(probe_manifest_path)
    mmp.validate_reported_probes(config, probe_names)
    return config


@dataclass(frozen=True)
class MonitoringRequest:
    """Parsed ``extra_args.monitoring`` request payload from the frontend."""

    monitors: list[str] | None
    return_probe_scores: bool
    events_only: bool = False


def parse_monitoring_request(request: Mapping[str, Any]) -> MonitoringRequest | None:
    """Extract and validate ``extra_args.monitoring``, or ``None`` if absent."""
    extra_args = request.get("extra_args")
    if not isinstance(extra_args, Mapping) or _MONITORING_KEY not in extra_args:
        return None
    raw = extra_args[_MONITORING_KEY]
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("extra_args.monitoring must be an object")

    raw_monitors = raw.get("monitors")
    monitors: list[str] | None
    if raw_monitors is None:
        monitors = None
    elif isinstance(raw_monitors, list) and all(
        isinstance(name, str) and name for name in raw_monitors
    ):
        monitors = list(raw_monitors)
    else:
        raise ValueError(
            "extra_args.monitoring.monitors must be a list of non-empty monitor names"
        )

    raw_return_scores = raw.get("return_probe_scores", False)
    if not isinstance(raw_return_scores, bool):
        raise ValueError("extra_args.monitoring.return_probe_scores must be a boolean")

    events_only = raw.get("events_only", False)
    if not isinstance(events_only, bool):
        raise ValueError("extra_args.monitoring.events_only must be a boolean")
    if events_only and raw_return_scores:
        raise ValueError("events_only and return_probe_scores are mutually exclusive")

    return MonitoringRequest(
        monitors=monitors,
        return_probe_scores=raw_return_scores,
        events_only=events_only,
    )


def _is_array(obj: Any) -> bool:
    """True for 2D NumPy-like score arrays without importing numpy at module load."""
    return hasattr(obj, "ndim") and hasattr(obj, "dtype") and hasattr(obj, "shape")


def _is_array_chunk_list(obj: Any) -> bool:
    """True for a non-mapping sequence of 2D NumPy-like score chunks (or empty list)."""
    return isinstance(obj, (list, tuple)) and (not obj or _is_array(obj[0]))


def _score_row_count(scores: Any) -> int:
    if scores is None:
        return 0
    if _is_array(scores):
        return int(scores.shape[0])
    if _is_array_chunk_list(scores):
        return sum(int(chunk.shape[0]) for chunk in scores)
    return max((len(values) for values in scores.values()), default=0)


def _concat_chunks(chunks: Sequence[Any]) -> Any:
    if not chunks:
        return None
    if len(chunks) == 1:
        return chunks[0]
    import numpy as np

    return np.concatenate(chunks, axis=0)


@dataclass
class _ScoreCursor:
    """Position in SGLang's append-only list of immutable score chunks.

    The live list can already contain later steps. Consume only through the
    generated-token cap, even when it falls in the middle of a chunk.
    """

    rows: int = 0
    index: int = 0
    offset: int = 0

    def has_new(self, scores: Any) -> bool:
        if not _is_array_chunk_list(scores):
            return _score_row_count(scores) > self.rows
        for i in range(self.index, len(scores)):
            if scores[i].shape[0] > (self.offset if i == self.index else 0):
                return True
        return False

    def take(self, scores: Any, cap: int | None = None) -> Any:
        if not _is_array_chunk_list(scores):
            end = _score_row_count(scores)
            if cap is not None:
                end = min(end, cap)
            start = self.rows
            if end <= start:
                return scores[:0] if cap is not None and _is_array(scores) else None
            self.rows = end
            if _is_array(scores):
                return scores[start:end]
            return {name: list(values[start:end]) for name, values in scores.items()}

        parts = []
        while self.index < len(scores) and (cap is None or self.rows < cap):
            chunk = scores[self.index]
            size = int(chunk.shape[0])
            end = size if cap is None else min(size, self.offset + cap - self.rows)
            if end > self.offset:
                parts.append(
                    chunk
                    if not self.offset and end == size
                    else chunk[self.offset : end]
                )
                self.rows += end - self.offset
            if end < size:
                self.offset = end
                break
            self.index += 1
            self.offset = 0
        if not self.rows:
            # Initial empty placeholders can be replaced by the first real row.
            self.index = 0
        if not parts and cap is not None and scores:
            return scores[0][:0]
        return _concat_chunks(parts)


def _merge_step_monitoring(
    role_monitoring: dict[str, Any] | None,
    segment_monitoring: dict[str, Any],
) -> dict[str, Any]:
    """Combine ``(role_monitoring, segment_monitoring)`` from ``ChoiceMonitor.step``
    into the single ``engine_data.monitoring`` dict emitted for one Dynamo chunk.

    On steps after the first, ``role_monitoring`` is ``None`` and
    ``segment_monitoring`` is returned unchanged. On the first step, both dicts
    can carry events/scores (e.g. when prompt scores and the first output row
    arrive together); their ``events`` merge by max and their ``scores``
    concatenate in token-position order, matching ``ChoiceMonitor``'s own
    deferred-prompt merge.
    """
    if not role_monitoring:
        return dict(segment_monitoring)
    if not segment_monitoring:
        return dict(role_monitoring)

    merged = dict(role_monitoring)
    seg_events = segment_monitoring.get("events")
    if seg_events:
        events = dict(merged.get("events") or {})
        for name, value in seg_events.items():
            events[name] = max(events.get(name, value), value)
        merged["events"] = events

    seg_scores = segment_monitoring.get("scores")
    if seg_scores:
        role_scores = merged.get("scores")
        if role_scores:
            combined: dict[str, dict[str, Any]] = {}
            for name, seg_entry in seg_scores.items():
                role_entry = role_scores.get(name)
                if role_entry is not None:
                    combined[name] = {
                        "first_position": role_entry["first_position"],
                        "values": list(role_entry["values"]) + list(seg_entry["values"]),
                    }
                else:
                    combined[name] = {
                        "first_position": seg_entry["first_position"],
                        "values": list(seg_entry["values"]),
                    }
            merged["scores"] = combined
        else:
            merged["scores"] = {
                name: {
                    "first_position": entry["first_position"],
                    "values": list(entry["values"]),
                }
                for name, entry in seg_scores.items()
            }
    return merged


@dataclass
class MonitorStepResult:
    """Released token IDs (with aligned logprobs) and MMP payload for one chunk."""

    token_ids: list[int]
    monitoring: dict[str, Any]
    log_probs: list[Any] | None = None
    top_logprobs: list[Any] | None = None


def extract_prompt_handoff(
    source: Mapping[str, Any] | None,
) -> tuple[dict[str, float] | None, tuple[str, ...]]:
    """Extract precomputed ``(prompt_events, fired)`` from a PD handoff dict.

    Accepts either:
    - a vLLM ``kv_transfer_params["goodfire_probe"]`` dict (or a
      ``kv_transfer_params`` dict containing ``"goodfire_probe"``), or
    - an SGLang ``meta_info`` dict carrying ``probe_prompt_events`` (or
      ``prompt_events`` + ``prompt_fired`` / ``fired``).

    Returns ``(None, ())`` when no prompt handoff fields are present.
    """
    if not isinstance(source, Mapping):
        return None, ()
    payload: Any = source
    if GOODFIRE_PROBE_KEY in source and isinstance(source[GOODFIRE_PROBE_KEY], Mapping):
        payload = source[GOODFIRE_PROBE_KEY]
    elif "probe_prompt_events" in source and isinstance(
        source["probe_prompt_events"], Mapping
    ):
        payload = source["probe_prompt_events"]

    raw_events = payload.get("prompt_events")
    raw_fired = payload.get("fired")
    if raw_fired is None:
        raw_fired = payload.get("prompt_fired")
    if raw_events is None and raw_fired is None:
        return None, ()

    events: dict[str, float] = {}
    if isinstance(raw_events, Mapping):
        for name, value in raw_events.items():
            if isinstance(name, str) and isinstance(value, (int, float)) and not isinstance(
                value, bool
            ):
                events[name] = float(value)
    fired: tuple[str, ...] = ()
    if isinstance(raw_fired, (list, tuple, set, frozenset)):
        fired = tuple(name for name in raw_fired if isinstance(name, str) and name)
    return events, fired


def attach_prefill_prompt_handoff(
    kv_transfer_params: dict[str, Any] | None,
    prompt_events: Mapping[str, float],
    fired: Sequence[str],
) -> dict[str, Any] | None:
    """Attach prefill-computed ``prompt_events`` and ``fired`` onto
    ``kv_transfer_params["goodfire_probe"]`` without clobbering fields already
    populated by the engine."""
    if kv_transfer_params is None:
        return None
    existing_probe = kv_transfer_params.get(GOODFIRE_PROBE_KEY)
    if not isinstance(existing_probe, Mapping):
        return kv_transfer_params
    probe = dict(existing_probe)
    if "prompt_events" not in probe:
        probe["prompt_events"] = {str(k): float(v) for k, v in prompt_events.items()}
    if "fired" not in probe:
        probe["fired"] = list(fired)
    return {**kv_transfer_params, GOODFIRE_PROBE_KEY: probe}


class PrefillMonitorSession:
    """Per-request prefill-side MMP prompt evaluator using only public
    ``goodfire_inference.mmp`` APIs."""

    def __init__(
        self,
        monitors: tuple[Any, ...],
        probes: tuple[Any, ...],
        *,
        needs_prompt_scores: bool,
        reduce_prompt_probe_scores: bool = False,
        probe_names: Sequence[str] | None = None,
    ) -> None:
        self._monitors = monitors
        self._probes = probes
        self._needs_prompt_scores = needs_prompt_scores
        self._reduce_prompt_probe_scores = bool(
            needs_prompt_scores and reduce_prompt_probe_scores
        )
        self._probe_names = tuple(probe_names) if probe_names is not None else None

    @property
    def return_probe_scores(self) -> bool:
        return True

    @property
    def return_prompt_probe_scores(self) -> bool:
        return self._needs_prompt_scores

    @property
    def reduce_prompt_probe_scores(self) -> bool:
        return self._reduce_prompt_probe_scores

    @property
    def prompt_monitor_names(self) -> list[str] | None:
        """Selected prompt-reading monitor names (``on`` in ``{"prompt", "both"}``),
        or ``None`` when no monitor reads the prompt."""
        names = [monitor.name for monitor in self._monitors if monitor.on != "output"]
        return names or None

    def evaluate_prompt(
        self,
        prompt_probe_scores: Any,
        prompt_tokens: int,
    ) -> tuple[dict[str, float], list[str]]:
        """Evaluate prompt monitors and return ``(prompt_events, fired)``."""
        if not self._needs_prompt_scores or prompt_probe_scores is None:
            return {}, []
        scores = prompt_probe_scores
        if _is_array_chunk_list(scores):
            scores = _concat_chunks(scores)
            if scores is None:
                return {}, []
        prompt_reduced = (
            self._reduce_prompt_probe_scores and _score_row_count(scores) == 1
        )
        mmp = _load_mmp_module()
        choice = mmp.ChoiceMonitor(
            self._monitors,
            self._probes,
            prompt_rows=True,
            prompt_scores=False,
            probe_names=self._probe_names,
            prompt_reduced=prompt_reduced,
        )
        role_monitoring, _ = choice.step(
            new_tokens=0,
            probe_scores=None,
            prompt_probe_scores=scores,
            prompt_tokens=prompt_tokens,
            finished=False,
            aborted=False,
        )
        prompt_events = dict((role_monitoring or {}).get("events") or {})
        fired = [
            monitor.name
            for monitor in self._monitors
            if monitor.repeat == "once" and monitor.name in prompt_events
        ]
        return prompt_events, fired


def start_prefill_monitoring(
    mmp_config: Any | None,
    request: Mapping[str, Any],
    *,
    n: int | None = 1,
    probe_names: Sequence[str] | None = None,
    allow_prompt_reduction: bool = True,
) -> PrefillMonitorSession | None:
    """Create a ``PrefillMonitorSession`` when ``request`` asks for monitoring."""
    monitoring_req = parse_monitoring_request(request)
    if monitoring_req is None:
        return None
    if n is not None and n != 1:
        raise ValueError(f"monitored requests only support n=1, got n={n}")
    if mmp_config is None:
        raise ValueError(
            "request asked for monitoring, but worker was not started with --mmp-config"
        )
    mmp = _load_mmp_module()
    monitors = mmp.select_monitors(mmp_config.monitors, monitoring_req.monitors)
    if monitors is None:
        return None
    prompt_rows = mmp.needs_prompt_scores(
        monitors,
        return_probe_scores=monitoring_req.return_probe_scores,
    )
    reduce_prompt = bool(
        allow_prompt_reduction
        and prompt_rows
        and mmp.can_reduce_prompt_max(
            monitors,
            return_probe_scores=monitoring_req.return_probe_scores,
        )
    )
    return PrefillMonitorSession(
        monitors,
        mmp_config.probes,
        needs_prompt_scores=prompt_rows,
        reduce_prompt_probe_scores=reduce_prompt,
        probe_names=probe_names,
    )


class WorkerMonitorSession:
    """Per-request streaming monitor state shared by SGLang and vLLM workers.

    Handles:
    - SGLang cumulative row slicing (both ``probe_scores`` and
      ``prompt_probe_scores``) and vLLM delta pass-through.
    - Disaggregated PD decode handoff: precomputed ``(prompt_events, fired)``
      from Prefill (via ``kv_transfer_params["goodfire_probe"]`` on vLLM or
      ``MetadataBuffers`` on SGLang) emitted on chunk 0 while honoring
      ``repeat = "once"`` without requiring prompt score rows on Decode.
    - Whole-token tail hold: newly sampled token IDs whose probe score row has
      not yet arrived are held in ``_pending_tokens`` (with aligned logprobs)
      until their score row arrives on the next engine output. For prompt-only
      events on aggregated SGLang, prompt evaluation suffices for release.
    - Final token release: when ``finished=True``, any remaining held token
      (such as the final EOS/stop token, which never ran through a forward
      pass) is released cleanly.
    """

    def __init__(
        self,
        choice_monitor: Any,
        *,
        prompt_rows: bool,
        cumulative_scores: bool,
        has_scored_probes: bool,
        prompt_events_only: bool = False,
        reduce_prompt_probe_scores: bool = False,
        once_monitor_names: Iterable[str] = (),
        precomputed_prompt_events: Mapping[str, float] | None = None,
        precomputed_fired: Iterable[str] = (),
        emit_handoff_prompt_scores: bool = False,
        events_only: bool = False,
        report_probes: Sequence[Any] = (),
        probe_names: Sequence[str] | None = None,
    ) -> None:
        self._choice = choice_monitor
        self._prompt_rows = prompt_rows
        self._cumulative_scores = cumulative_scores
        self._has_scored_probes = has_scored_probes
        self._prompt_events_only = prompt_events_only
        self._prompt_evaluated = False
        self._reduce_prompt_probe_scores = bool(
            prompt_rows and reduce_prompt_probe_scores
        )

        self._once_monitor_names: frozenset[str] = frozenset(once_monitor_names)
        self._suppressed_once: set[str] = {
            name for name in precomputed_fired if name in self._once_monitor_names
        }
        self._pending_prompt_events: dict[str, float] | None = (
            {str(k): float(v) for k, v in precomputed_prompt_events.items()}
            if precomputed_prompt_events is not None
            else None
        )
        self._prompt_events_emitted = False
        self._emit_handoff_prompt_scores = emit_handoff_prompt_scores
        self._events_only = events_only
        self._report_probes: tuple[Any, ...] = tuple(report_probes)
        self._probe_names: tuple[str, ...] | None = (
            tuple(probe_names) if probe_names is not None else None
        )
        self._prompt_scores_emitted = False

        self._output_cursor = _ScoreCursor()
        self._prompt_cursor = _ScoreCursor()
        self._total_generated = 0
        self._total_scored_rows = 0
        self._emitted_tokens = 0

        self._pending_tokens: list[int] = []
        self._pending_log_probs: list[Any] | None = None
        self._pending_top_logprobs: list[Any] | None = None

    @property
    def return_probe_scores(self) -> bool:
        return True

    @property
    def return_prompt_probe_scores(self) -> bool:
        return self._prompt_rows

    @property
    def reduce_prompt_probe_scores(self) -> bool:
        return self._reduce_prompt_probe_scores

    def has_new_rows(
        self,
        probe_scores: Any,
        prompt_probe_scores: Any,
        *,
        has_prompt_handoff: bool = False,
    ) -> bool:
        """Whether this engine output brings unscored-yet probe rows or pending
        precomputed prompt events."""
        if not self._prompt_events_emitted and (
            self._pending_prompt_events is not None or has_prompt_handoff
        ):
            return True
        # Delta-mode cursors stay at zero, so this also tests nonempty vLLM rows.
        if probe_scores is not None and self._output_cursor.has_new(probe_scores):
            return True
        if (
            self._prompt_rows
            and prompt_probe_scores is not None
            and self._prompt_cursor.has_new(prompt_probe_scores)
        ):
            return True
        if (
            self._emit_handoff_prompt_scores
            and not self._prompt_scores_emitted
            and prompt_probe_scores is not None
            and _score_row_count(prompt_probe_scores) > 0
        ):
            return True
        return False

    def _format_handoff_prompt_scores(
        self,
        prompt_probe_scores: Any,
    ) -> dict[str, dict[str, Any]] | None:
        """Format prompt probe scores handed off to disaggregated Decode for
        ``return_probe_scores=True``."""
        if prompt_probe_scores is None or not self._report_probes:
            return None
        scores = prompt_probe_scores
        if _is_array_chunk_list(scores):
            total = _score_row_count(scores)
            if total == 0:
                return None
            scores = _concat_chunks(scores)
            if scores is None:
                return None
        if _score_row_count(scores) == 0:
            return None
        formatted: dict[str, dict[str, Any]] = {}
        if _is_array(scores):
            if self._probe_names is None:
                return None
            col_index = {name: idx for idx, name in enumerate(self._probe_names)}
            for probe in self._report_probes:
                idx = col_index.get(probe.name)
                if idx is None:
                    continue
                col = scores[:, idx].tolist()
                formatted[probe.name] = {
                    "first_position": 0,
                    "values": [None if v != v else float(v) for v in col],
                }
        elif isinstance(scores, Mapping):
            for probe in self._report_probes:
                vals = scores.get(probe.name)
                if vals is None:
                    continue
                formatted[probe.name] = {
                    "first_position": 0,
                    "values": [
                        None if v is None or v != v else float(v) for v in vals
                    ],
                }
        return formatted or None

    def _slice_output_scores(
        self,
        probe_scores: Any,
    ) -> tuple[Any, int]:
        if probe_scores is None:
            return None, 0
        if self._cumulative_scores:
            start = self._output_cursor.rows
            delta = self._output_cursor.take(probe_scores, self._total_generated)
            return delta, self._output_cursor.rows - start
        if _is_array(probe_scores):
            return probe_scores, int(probe_scores.shape[0])
        if _is_array_chunk_list(probe_scores):
            total = _score_row_count(probe_scores)
            return _concat_chunks(probe_scores), total
        delta = {name: list(values) for name, values in probe_scores.items()}
        return delta, _score_row_count(delta)

    def _slice_prompt_scores(
        self,
        prompt_probe_scores: Any,
    ) -> Any:
        if not self._prompt_rows or prompt_probe_scores is None:
            return None
        if self._cumulative_scores:
            return self._prompt_cursor.take(prompt_probe_scores)
        available = _score_row_count(prompt_probe_scores)
        if available == 0:
            return None
        if _is_array(prompt_probe_scores):
            return prompt_probe_scores
        if _is_array_chunk_list(prompt_probe_scores):
            return _concat_chunks(prompt_probe_scores)
        return {name: list(values) for name, values in prompt_probe_scores.items()}

    def step(
        self,
        token_ids: Sequence[int],
        *,
        probe_scores: Any,
        prompt_probe_scores: Any,
        prompt_tokens: int,
        finished: bool,
        aborted: bool = False,
        log_probs: Sequence[Any] | None = None,
        top_logprobs: Sequence[Any] | None = None,
        precomputed_prompt_events: Mapping[str, float] | None = None,
        precomputed_fired: Iterable[str] | None = None,
    ) -> MonitorStepResult:
        """Advance one engine output and return the released tokens + MMP dict."""
        new_tokens = len(token_ids)
        self._total_generated += new_tokens

        if precomputed_fired:
            for name in precomputed_fired:
                if name in self._once_monitor_names:
                    self._suppressed_once.add(name)

        delta_scores, new_output_rows = self._slice_output_scores(probe_scores)
        self._total_scored_rows += new_output_rows
        delta_prompt = self._slice_prompt_scores(prompt_probe_scores)

        role_monitoring, segment_monitoring = self._choice.step(
            new_tokens=new_tokens,
            probe_scores=delta_scores,
            prompt_probe_scores=delta_prompt,
            prompt_tokens=prompt_tokens,
            finished=finished,
            aborted=aborted,
        )
        if self._suppressed_once and segment_monitoring.get("events"):
            filtered_events = {
                name: value
                for name, value in segment_monitoring["events"].items()
                if name not in self._suppressed_once
            }
            segment_monitoring = dict(segment_monitoring)
            if filtered_events:
                segment_monitoring["events"] = filtered_events
            else:
                segment_monitoring.pop("events", None)

        monitoring = _merge_step_monitoring(role_monitoring, segment_monitoring)
        if self._events_only:
            # Keep the monitoring envelope, including {} for eventless segments.
            monitoring.pop("scores", None)
            if "probes" in monitoring and not monitoring["probes"]:
                monitoring["probes"] = [asdict(p) for p in self._report_probes]

        # Emit precomputed prompt events from Prefill once (when delivered on
        # chunk 0, or on the first chunk carrying them).
        if not self._prompt_events_emitted and (
            self._pending_prompt_events is not None
            or precomputed_prompt_events is not None
        ):
            self._prompt_events_emitted = True
            handoff_events = self._pending_prompt_events
            self._pending_prompt_events = None
            if precomputed_prompt_events:
                merged_handoff = dict(handoff_events or {})
                for name, value in precomputed_prompt_events.items():
                    fval = float(value)
                    merged_handoff[name] = max(merged_handoff.get(name, fval), fval)
                handoff_events = merged_handoff
            if handoff_events:
                events = dict(monitoring.get("events") or {})
                for name, value in handoff_events.items():
                    events[name] = max(events.get(name, value), value)
                monitoring["events"] = events

        if (
            self._emit_handoff_prompt_scores
            and not self._prompt_scores_emitted
            and prompt_probe_scores is not None
        ):
            formatted_prompt_scores = self._format_handoff_prompt_scores(
                prompt_probe_scores
            )
            if formatted_prompt_scores:
                self._prompt_scores_emitted = True
                merged_scores = _merge_step_monitoring(
                    {"scores": formatted_prompt_scores},
                    {"scores": monitoring["scores"]} if monitoring.get("scores") else {},
                )["scores"]
                monitoring = {**monitoring, "scores": merged_scores}

        # Append incoming tokens and keep optional per-token logprobs aligned.
        self._pending_tokens.extend(token_ids)
        if log_probs is not None:
            if self._pending_log_probs is None:
                self._pending_log_probs = []
            self._pending_log_probs.extend(log_probs)
        if top_logprobs is not None:
            if self._pending_top_logprobs is None:
                self._pending_top_logprobs = []
            self._pending_top_logprobs.extend(top_logprobs)

        if finished or not self._has_scored_probes:
            release_count = len(self._pending_tokens)
        elif self._prompt_events_only:
            # The prompt envelope appears only after ChoiceMonitor has evaluated
            # all prompt rows. No selected monitor consumes the next decode row.
            self._prompt_evaluated |= "prompt_token_count" in monitoring
            release_count = len(self._pending_tokens) if self._prompt_evaluated else 0
        else:
            scored_cap = min(self._total_scored_rows, self._total_generated)
            release_count = max(
                0,
                min(len(self._pending_tokens), scored_cap - self._emitted_tokens),
            )

        emitted_tokens = self._pending_tokens[:release_count]
        del self._pending_tokens[:release_count]
        self._emitted_tokens += release_count

        emitted_log_probs: list[Any] | None = None
        if self._pending_log_probs is not None:
            lp_count = min(release_count, len(self._pending_log_probs))
            emitted_log_probs = self._pending_log_probs[:lp_count]
            del self._pending_log_probs[:lp_count]
            if not emitted_log_probs:
                emitted_log_probs = None

        emitted_top_logprobs: list[Any] | None = None
        if self._pending_top_logprobs is not None:
            tlp_count = min(release_count, len(self._pending_top_logprobs))
            emitted_top_logprobs = self._pending_top_logprobs[:tlp_count]
            del self._pending_top_logprobs[:tlp_count]
            if not emitted_top_logprobs:
                emitted_top_logprobs = None

        return MonitorStepResult(
            token_ids=emitted_tokens,
            monitoring=monitoring,
            log_probs=emitted_log_probs,
            top_logprobs=emitted_top_logprobs,
        )


def start_monitoring(
    mmp_config: Any | None,
    request: Mapping[str, Any],
    *,
    n: int | None = 1,
    cumulative_scores: bool,
    disaggregated_decode: bool = False,
    precomputed_prompt_events: Mapping[str, float] | None = None,
    precomputed_fired: Iterable[str] | None = None,
    probe_names: Sequence[str] | None = None,
    allow_prompt_reduction: bool = True,
) -> WorkerMonitorSession | None:
    """Create a ``WorkerMonitorSession`` when ``request`` asks for monitoring.

    Returns ``None`` when ``extra_args.monitoring`` is absent. Raises
    ``ValueError`` when monitoring is requested with ``n != 1``, without
    ``--mmp-config``, or with unknown monitor names.

    When ``disaggregated_decode=True`` (or ``precomputed_prompt_events`` is
    supplied), Prefill already evaluated the prompt and handed off
    ``(prompt_events, fired)``. Decode configures ``ChoiceMonitor`` for output
    tokens only (using only public ``goodfire_inference.mmp`` APIs) and emits
    the precomputed prompt events on chunk 0.
    """
    monitoring_req = parse_monitoring_request(request)
    if monitoring_req is None:
        return None
    if n is not None and n != 1:
        raise ValueError(f"monitored requests only support n=1, got n={n}")
    if mmp_config is None:
        raise ValueError(
            "request asked for monitoring, but worker was not started with --mmp-config"
        )
    mmp = _load_mmp_module()
    monitors = mmp.select_monitors(mmp_config.monitors, monitoring_req.monitors)
    if monitors is None:
        return None

    fired_set = set(precomputed_fired or ())
    is_disagg = disaggregated_decode or precomputed_prompt_events is not None
    if is_disagg:
        # Prefill already evaluated the prompt. Keep only output-capable
        # monitors not already fired under repeat="once", rewriting on="both"
        # to on="output" so ChoiceMonitor does not expect prompt rows on Decode.
        decode_monitors = tuple(
            replace(m, on="output") if m.on == "both" else m
            for m in monitors
            if m.on != "prompt"
            and not (m.repeat == "once" and m.name in fired_set)
        )
        prompt_rows = False
        prompt_scores = False
        reduce_prompt = False
    else:
        decode_monitors = monitors
        prompt_rows = mmp.needs_prompt_scores(
            monitors,
            return_probe_scores=monitoring_req.return_probe_scores,
        )
        prompt_scores = monitoring_req.return_probe_scores
        reduce_prompt = bool(
            allow_prompt_reduction
            and prompt_rows
            and mmp.can_reduce_prompt_max(
                monitors,
                return_probe_scores=monitoring_req.return_probe_scores,
            )
        )

    # ChoiceMonitor checks coverage for every probe it reads or reports.
    # Only skip reporting if the monitors already read every configured probe.
    reported = mmp_config.probes
    if monitoring_req.events_only and cumulative_scores and probe_names is not None:
        active = {name for monitor in decode_monitors for name, _ in monitor.columns}
        if all(probe.name in active for probe in reported):
            reported = ()
    choice = mmp.ChoiceMonitor(
        decode_monitors,
        reported,
        prompt_rows=prompt_rows,
        prompt_scores=prompt_scores,
        probe_names=probe_names,
        prompt_reduced=reduce_prompt,
    )
    has_scored_probes = bool(
        {name for monitor in monitors for name, _ in monitor.columns}
        | {probe.name for probe in mmp_config.probes}
    )
    once_monitor_names = tuple(
        m.name for m in decode_monitors if m.repeat == "once"
    )
    return WorkerMonitorSession(
        choice,
        prompt_rows=prompt_rows,
        cumulative_scores=cumulative_scores,
        has_scored_probes=has_scored_probes,
        prompt_events_only=(
            monitoring_req.events_only
            and cumulative_scores
            and prompt_rows
            and not is_disagg
            and bool(monitors)
            and all(m.on == "prompt" for m in monitors)
        ),
        reduce_prompt_probe_scores=reduce_prompt,
        once_monitor_names=once_monitor_names,
        precomputed_prompt_events=precomputed_prompt_events,
        precomputed_fired=fired_set,
        emit_handoff_prompt_scores=bool(
            is_disagg and monitoring_req.return_probe_scores
        ),
        events_only=monitoring_req.events_only,
        report_probes=mmp_config.probes,
        probe_names=probe_names,
    )
