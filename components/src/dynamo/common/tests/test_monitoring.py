# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.common.monitoring (shared SGLang & vLLM MMP worker module)."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from dynamo.common.monitoring import (
    attach_prefill_prompt_handoff,
    extract_prompt_handoff,
    load_worker_mmp_config,
    parse_monitoring_request,
    start_monitoring,
    start_prefill_monitoring,
)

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

[mmp.monitors.end_check]
return_when = "on_request"
event_threshold = 0.9
[mmp.monitors.end_check.config]
probe = "harm"
on = "output"
read = "end"
"""


class WorkerMonitoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.mmp_path = pathlib.Path(self._tmpdir.name) / "mmp.toml"
        self.mmp_path.write_text(MMP_TOML, encoding="utf-8")
        self.mmp_config = load_worker_mmp_config(
            str(self.mmp_path),
            probe_names=("harm", "prompt_guard"),
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_load_worker_mmp_config_validation(self) -> None:
        self.assertIsNone(load_worker_mmp_config(None))

        with self.assertRaisesRegex(ValueError, "unknown probes"):
            load_worker_mmp_config(str(self.mmp_path), probe_names=("harm",))

        with self.assertRaisesRegex(ValueError, "--probe-manifest"):
            load_worker_mmp_config(str(self.mmp_path), probe_manifest_path=None)

    def test_parse_and_refuse_n_gt_1_and_invalid_requests(self) -> None:
        self.assertIsNone(parse_monitoring_request({}))
        self.assertIsNone(start_monitoring(self.mmp_config, {}, cumulative_scores=True))

        req = {"extra_args": {"monitoring": {"monitors": ["harm"], "return_probe_scores": False}}}
        with self.assertRaisesRegex(ValueError, "n=1"):
            start_monitoring(self.mmp_config, req, n=2, cumulative_scores=True)

        with self.assertRaisesRegex(ValueError, "--mmp-config"):
            start_monitoring(None, req, n=1, cumulative_scores=True)

        bad_mon = {"extra_args": {"monitoring": {"monitors": ["unknown"]}}}
        with self.assertRaisesRegex(ValueError, "unknown monitors"):
            start_monitoring(self.mmp_config, bad_mon, n=1, cumulative_scores=False)

        bad_shape = {"extra_args": {"monitoring": "harm"}}
        with self.assertRaisesRegex(ValueError, "must be an object"):
            parse_monitoring_request(bad_shape)

    def test_events_only_contract(self) -> None:
        for invalid in (
            {"events_only": 1},
            {"events_only": True, "return_probe_scores": True},
        ):
            with self.assertRaisesRegex(ValueError, "events_only"):
                parse_monitoring_request({"extra_args": {"monitoring": invalid}})
        req = {
            "extra_args": {"monitoring": {"monitors": ["harm"], "events_only": True}}
        }
        with self.assertRaisesRegex(ValueError, "prompt_guard"):
            start_monitoring(
                self.mmp_config, req, cumulative_scores=True, probe_names=("harm",)
            )

        session = start_monitoring(
            self.mmp_config,
            req,
            cumulative_scores=True,
            probe_names=("harm", "prompt_guard"),
        )
        assert session is not None
        # The unselected probe cannot authorize release of a token missing its harm score.
        with self.assertRaisesRegex(ValueError, "unequal lengths"):
            session.step(
                [10, 11],
                probe_scores={"harm": [0.1], "prompt_guard": [0.1, 0.2]},
                prompt_probe_scores=None,
                prompt_tokens=2,
                finished=False,
            )

    def test_cumulative_cursor_and_events_only_parity(self) -> None:
        # One live list: future rows visible early, partial chunks, a boundary
        # spanning multiple chunks, delayed prompt, eventless output and EOS.
        names = ("harm", "prompt_guard")

        def run(compact):
            request = {
                "extra_args": {
                    "monitoring": {
                        "monitors": ["harm", "prompt_guard", "both_once", "end_check"],
                        "events_only": compact,
                    }
                }
            }
            session = start_monitoring(
                self.mmp_config,
                request,
                cumulative_scores=True,
                probe_names=names,
                allow_prompt_reduction=False,
            )
            assert session is not None
            prompt = [np.array([[0.1, 0.85]])]
            history = [np.array([[0.2, 0.0], [0.8, 0.0]])]
            results = []
            for i, ids in enumerate(([10], [11, 12], [13], [14, 2])):
                if i == 1:
                    prompt.append(np.array([[0.1, 0.0]]))
                    history.append(np.array([[0.3, 0.0]]))
                if i == 2:
                    history.append(np.array([[0.1, 0.0]]))
                if i == 3:
                    history.append(np.array([[0.95, 0.0]]))
                self.assertTrue(session.has_new_rows(history, prompt))
                result = session.step(
                    ids,
                    probe_scores=history,
                    prompt_probe_scores=prompt,
                    prompt_tokens=2,
                    finished=i == 3,
                    log_probs=[-float(t) for t in ids],
                    top_logprobs=[[t] for t in ids],
                )
                if compact:
                    self.assertNotIn("scores", result.monitoring)
                else:
                    result.monitoring.pop("scores", None)
                results.append(result)
            self.assertFalse(session.has_new_rows(history, prompt))
            return results

        full = run(False)
        self.assertEqual(run(True), full)
        self.assertEqual(
            full[1].monitoring["events"],
            {
                "harm": 0.8,
                "both_once": 0.8,
                "prompt_guard": 0.85,
            },
        )
        self.assertEqual(full[2].monitoring, {})
        self.assertEqual(full[3].monitoring["events"]["end_check"], 0.95)
        self.assertEqual(
            [t for step in full for t in step.token_ids], [10, 11, 12, 13, 14, 2]
        )

    def test_prompt_events_release_only_after_prompt_is_complete(self) -> None:
        for names, events_only, score, early in (
            (["prompt_guard"], True, 0.9, True),
            (["prompt_guard"], True, 0.2, True),
            (["prompt_guard", "harm"], True, 0.9, False),
            (["prompt_guard"], False, 0.9, False),
        ):
            options = {"monitors": names, "events_only": events_only}
            session = start_monitoring(
                self.mmp_config,
                {"extra_args": {"monitoring": options}},
                cumulative_scores=True,
                probe_names=("harm", "prompt_guard"),
                allow_prompt_reduction=False,
            )
            assert session is not None
            prompt = [np.array([[0.0, 0.1]])]
            rows = []
            kwargs = {
                "probe_scores": rows,
                "prompt_probe_scores": prompt,
                "prompt_tokens": 2,
            }
            self.assertEqual(session.step([10], finished=False, **kwargs).token_ids, [])
            prompt.append(np.array([[0.0, score]]))
            result = session.step([], finished=False, **kwargs)
            self.assertEqual(
                result.monitoring.get("events", {}).get("prompt_guard"),
                score if score == 0.9 else None,
            )
            self.assertEqual(result.token_ids, [10] if early else [])
            rows.append(np.array([[0.0, 0.0]]))
            next_step = session.step([11], finished=False, **kwargs)
            self.assertEqual(next_step.token_ids, [11] if early else [10])
            last = session.step([], finished=True, **kwargs)
            self.assertEqual(last.token_ids, [] if early else [11])

    def test_cursor_does_not_rescan_old_chunks(self) -> None:
        class History(list):
            reads = 0

            def __iter__(self):
                for index in range(len(self)):
                    yield self[index]

            def __getitem__(self, index):
                self.reads += 1
                return super().__getitem__(index)

        session = start_monitoring(
            self.mmp_config,
            {"extra_args": {"monitoring": {"monitors": ["harm"], "events_only": True}}},
            cumulative_scores=True,
            probe_names=("harm", "prompt_guard"),
        )
        assert session is not None
        history = History()
        for i in range(128):
            history.append(np.array([[0.1, 0.0]]))
            self.assertTrue(session.has_new_rows(history, None))
            session.step(
                [i],
                probe_scores=history,
                prompt_probe_scores=None,
                prompt_tokens=2,
                finished=False,
            )
        self.assertLess(history.reads, 10 * len(history))
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            session.step(
                [128, 129],
                probe_scores=history,
                prompt_probe_scores=None,
                prompt_tokens=2,
                finished=True,
            )

    def test_events_only_preserves_pd_handoff_and_coverage(self) -> None:
        request = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["prompt_guard"],
                    "events_only": True,
                }
            }
        }
        for cumulative in (True, False):
            session = start_monitoring(
                self.mmp_config,
                request,
                cumulative_scores=cumulative,
                disaggregated_decode=True,
                probe_names=("harm", "prompt_guard"),
            )
            assert session is not None
            first = session.step(
                [1],
                probe_scores=None,
                prompt_probe_scores=None,
                prompt_tokens=2,
                finished=False,
                precomputed_prompt_events={"prompt_guard": 0.95},
            )
            self.assertEqual(first.monitoring["events"], {"prompt_guard": 0.95})
            self.assertEqual(first.token_ids, [])
            row = np.array([[0.2, 0.0]])
            next_step = session.step(
                [2],
                probe_scores=[row] if cumulative else row,
                prompt_probe_scores=None,
                prompt_tokens=2,
                finished=False,
            )
            self.assertEqual(next_step.monitoring, {})
            self.assertEqual(next_step.token_ids, [1])
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                session.step(
                    [3],
                    probe_scores=None,
                    prompt_probe_scores=None,
                    prompt_tokens=2,
                    finished=True,
                )

    def test_needs_prompt_scores_flags(self) -> None:
        out_only = {
            "extra_args": {
                "monitoring": {"monitors": ["harm"], "return_probe_scores": False}
            }
        }
        sess = start_monitoring(self.mmp_config, out_only, cumulative_scores=True)
        assert sess is not None
        self.assertTrue(sess.return_probe_scores)
        self.assertFalse(sess.return_prompt_probe_scores)
        self.assertFalse(sess.reduce_prompt_probe_scores)

        out_with_scores = {
            "extra_args": {
                "monitoring": {"monitors": ["harm"], "return_probe_scores": True}
            }
        }
        sess_scores = start_monitoring(
            self.mmp_config, out_with_scores, cumulative_scores=False
        )
        assert sess_scores is not None
        self.assertTrue(sess_scores.return_prompt_probe_scores)
        self.assertFalse(sess_scores.reduce_prompt_probe_scores)

        prompt_mon = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "prompt_guard"],
                    "return_probe_scores": False,
                }
            }
        }
        sess_prompt = start_monitoring(
            self.mmp_config, prompt_mon, cumulative_scores=True
        )
        assert sess_prompt is not None
        self.assertTrue(sess_prompt.return_prompt_probe_scores)
        self.assertTrue(sess_prompt.reduce_prompt_probe_scores)

    def test_sglang_cumulative_output_and_prompt_slicing_with_tail_hold_and_eos_release(
        self,
    ) -> None:
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "prompt_guard"],
                    "return_probe_scores": False,
                }
            }
        }
        sess = start_monitoring(
            self.mmp_config, req, cumulative_scores=True, allow_prompt_reduction=False
        )
        assert sess is not None

        prompt_harm = [0.0, 0.1, 0.2]
        prompt_guard = [0.1, 0.85, 0.2]

        # Step 0: prefill scored prompt (3 tokens), sampled t0=101, 0 output rows yet.
        # t0 is held; zero-token chunk carries prompt monitoring + prompt event!
        r0 = sess.step(
            [101],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores={"harm": prompt_harm, "prompt_guard": prompt_guard},
            prompt_tokens=3,
            finished=False,
            log_probs=[-0.1],
            top_logprobs=[[{"token_id": 101}]],
        )
        self.assertEqual(r0.token_ids, [])
        self.assertIsNone(r0.log_probs)
        self.assertIsNone(r0.top_logprobs)
        self.assertEqual(r0.monitoring["prompt_token_count"], 3)
        self.assertEqual(r0.monitoring["events"], {"prompt_guard": 0.85})
        self.assertEqual(len(r0.monitoring["probes"]), 2)

        # Step 1: decode ran on t0 -> score 0.2 (below threshold), sampled t1=102.
        # SGLang repeats cumulative prompt_probe_scores — must NOT re-fire prompt_guard!
        r1 = sess.step(
            [102],
            probe_scores={"harm": [0.2], "prompt_guard": [0.0]},
            prompt_probe_scores={"harm": prompt_harm, "prompt_guard": prompt_guard},
            prompt_tokens=3,
            finished=False,
            log_probs=[-0.2],
            top_logprobs=[[{"token_id": 102}]],
        )
        self.assertEqual(r1.token_ids, [101])
        self.assertEqual(r1.log_probs, [-0.1])
        self.assertEqual(r1.top_logprobs, [[{"token_id": 101}]])
        self.assertNotIn("events", r1.monitoring)
        self.assertEqual(
            r1.monitoring["scores"]["harm"],
            {"first_position": 3, "values": [0.2]},
        )

        # Step 2 (finish): decode ran on t1 -> cumulative [0.2, 0.92], sampled EOS=2.
        # Releases held t1 AND final EOS token together; harm event fires at 0.92.
        r2 = sess.step(
            [2],
            probe_scores={"harm": [0.2, 0.92], "prompt_guard": [0.0, 0.0]},
            prompt_probe_scores={"harm": prompt_harm, "prompt_guard": prompt_guard},
            prompt_tokens=3,
            finished=True,
            log_probs=[-0.05],
            top_logprobs=[[{"token_id": 2}]],
        )
        self.assertEqual(r2.token_ids, [102, 2])
        self.assertEqual(r2.log_probs, [-0.2, -0.05])
        self.assertEqual(r2.top_logprobs, [[{"token_id": 102}], [{"token_id": 2}]])
        self.assertEqual(r2.monitoring["events"], {"harm": 0.92})
        self.assertEqual(
            r2.monitoring["scores"]["harm"],
            {"first_position": 4, "values": [0.92]},
        )

    def test_sglang_chunked_prefill_prompt_rows_across_two_steps(self) -> None:
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "prompt_guard"],
                    "return_probe_scores": False,
                }
            }
        }
        sess = start_monitoring(
            self.mmp_config, req, cumulative_scores=True, allow_prompt_reduction=False
        )
        assert sess is not None

        # Chunk 0: first 2 of 4 prompt tokens (zero generated tokens).
        self.assertTrue(
            sess.has_new_rows(
                {"harm": [], "prompt_guard": []},
                {"harm": [0.0, 0.0], "prompt_guard": [0.1, 0.2]},
            )
        )
        r0 = sess.step(
            [],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores={"harm": [0.0, 0.0], "prompt_guard": [0.1, 0.2]},
            prompt_tokens=4,
            finished=False,
        )
        self.assertEqual(r0.token_ids, [])
        self.assertEqual(r0.monitoring, {})

        # Chunk 1: remaining 2 prompt tokens (cumulative 4) + first sampled token.
        r1 = sess.step(
            [50],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores={
                "harm": [0.0, 0.0, 0.0, 0.0],
                "prompt_guard": [0.1, 0.2, 0.91, 0.0],
            },
            prompt_tokens=4,
            finished=False,
        )
        self.assertEqual(r1.token_ids, [])
        self.assertEqual(r1.monitoring["prompt_token_count"], 4)
        self.assertEqual(r1.monitoring["events"], {"prompt_guard": 0.91})

    def test_vllm_delta_slicing_worked_example_and_zero_token_finish(self) -> None:
        """Worked example: [t0, t1] with 1 row, then [t2] with 2 rows."""
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "end_check"],
                    "return_probe_scores": False,
                }
            }
        }
        sess = start_monitoring(self.mmp_config, req, cumulative_scores=False)
        assert sess is not None

        # Step 0: [t0, t1] with 1 output row [0.10] -> holds t1, emits t0.
        r0 = sess.step(
            [10, 11],
            probe_scores={"harm": [0.10], "prompt_guard": [0.0]},
            prompt_probe_scores=None,
            prompt_tokens=12,
            finished=False,
        )
        self.assertEqual(r0.token_ids, [10])
        self.assertEqual(r0.monitoring["prompt_token_count"], 12)
        self.assertNotIn("events", r0.monitoring)

        # Step 1: [t2] with 2 delta rows [0.93, 0.95] -> emits [t1, t2] with harm=0.95.
        r1 = sess.step(
            [12],
            probe_scores={"harm": [0.93, 0.95], "prompt_guard": [0.0, 0.0]},
            prompt_probe_scores=None,
            prompt_tokens=12,
            finished=False,
        )
        self.assertEqual(r1.token_ids, [11, 12])
        self.assertEqual(r1.monitoring["events"], {"harm": 0.95})
        self.assertEqual(
            r1.monitoring["scores"]["harm"],
            {"first_position": 13, "values": [0.93, 0.95]},
        )

        # Step 2: zero-token finish chunk -> read="end" monitor fires on last scored row (0.95 >= 0.9).
        r2 = sess.step(
            [],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores=None,
            prompt_tokens=12,
            finished=True,
        )
        self.assertEqual(r2.token_ids, [])
        self.assertEqual(r2.monitoring, {"events": {"end_check": 0.95}})

    def test_max_tokens_one_releases_single_unscored_token_on_finish(self) -> None:
        req = {
            "extra_args": {
                "monitoring": {"monitors": ["harm"], "return_probe_scores": False}
            }
        }
        sess = start_monitoring(self.mmp_config, req, cumulative_scores=False)
        assert sess is not None

        r0 = sess.step(
            [77],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores=None,
            prompt_tokens=5,
            finished=True,
        )
        self.assertEqual(r0.token_ids, [77])
        self.assertEqual(r0.monitoring["prompt_token_count"], 5)

    def test_abort_skips_coverage_mismatch_and_end_monitors(self) -> None:
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "end_check"],
                    "return_probe_scores": False,
                }
            }
        }
        sess = start_monitoring(self.mmp_config, req, cumulative_scores=False)
        assert sess is not None

        # Step 0: [t0, t1] with 1 row (0.95) -> emits t0, holds t1.
        r0 = sess.step(
            [10, 11],
            probe_scores={"harm": [0.95], "prompt_guard": [0.0]},
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=False,
        )
        self.assertEqual(r0.token_ids, [10])
        self.assertEqual(r0.monitoring["events"], {"harm": 0.95})

        # Aborted finish with missing score rows: no coverage error, no end_check event, releases held t1.
        r1 = sess.step(
            [12, 13],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=True,
            aborted=True,
        )
        self.assertEqual(r1.token_ids, [11, 12, 13])
        self.assertEqual(r1.monitoring, {})

    def test_return_probe_scores_merges_step0_prompt_and_output_scores(self) -> None:
        req = {
            "extra_args": {
                "monitoring": {"monitors": ["harm"], "return_probe_scores": True}
            }
        }
        sess = start_monitoring(self.mmp_config, req, cumulative_scores=False)
        assert sess is not None

        r0 = sess.step(
            [10, 11],
            probe_scores={"harm": [0.3], "prompt_guard": [0.0]},
            prompt_probe_scores={"harm": [0.1, 0.2], "prompt_guard": [0.0, 0.0]},
            prompt_tokens=2,
            finished=False,
        )
        self.assertEqual(r0.token_ids, [10])
        self.assertEqual(
            r0.monitoring["scores"]["harm"],
            {"first_position": 0, "values": [0.1, 0.2, 0.3]},
        )

        r1 = sess.step(
            [12],
            probe_scores={"harm": [0.4], "prompt_guard": [0.0]},
            prompt_probe_scores=None,
            prompt_tokens=2,
            finished=True,
        )
        self.assertEqual(r1.token_ids, [11, 12])
        self.assertEqual(
            r1.monitoring["scores"]["harm"],
            {"first_position": 3, "values": [0.4]},
        )

    def test_vllm_disaggregated_pd_handoff_emits_prompt_events_and_honors_repeat_once(
        self,
    ) -> None:
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["prompt_guard", "both_once", "both_always", "harm"],
                    "return_probe_scores": False,
                }
            }
        }
        # Prefill side evaluates prompt rows and attaches (prompt_events, fired)
        # onto kv_transfer_params["goodfire_probe"].
        prefill = start_prefill_monitoring(self.mmp_config, req, n=1)
        assert prefill is not None
        self.assertTrue(prefill.return_probe_scores)
        self.assertTrue(prefill.return_prompt_probe_scores)

        prompt_events, fired = prefill.evaluate_prompt(
            {
                "harm": [0.1, 0.82, 0.2],
                "prompt_guard": [0.0, 0.91, 0.0],
            },
            prompt_tokens=3,
        )
        self.assertEqual(
            prompt_events,
            {"prompt_guard": 0.91, "both_once": 0.82, "both_always": 0.82},
        )
        self.assertEqual(fired, ["both_once"])

        kv_params = attach_prefill_prompt_handoff(
            {
                "remote_engine_id": "eng-0",
                "goodfire_probe": {"hash": "h1", "prefix_len": 3, "state_b64": "AAAA"},
            },
            prompt_events,
            fired,
        )
        assert kv_params is not None
        extracted_events, extracted_fired = extract_prompt_handoff(kv_params)
        self.assertEqual(extracted_events, prompt_events)
        self.assertEqual(extracted_fired, ("both_once",))

        # Decode side starts with precomputed prompt handoff; does NOT need prompt rows.
        sess = start_monitoring(
            self.mmp_config,
            req,
            n=1,
            cumulative_scores=False,
            disaggregated_decode=True,
            precomputed_prompt_events=extracted_events,
            precomputed_fired=extracted_fired,
        )
        assert sess is not None
        self.assertTrue(sess.return_probe_scores)
        self.assertFalse(sess.return_prompt_probe_scores)

        # Chunk 0: 0 output rows yet -> emits prompt events cleanly.
        r0 = sess.step(
            [101],
            probe_scores={"harm": [], "prompt_guard": []},
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=False,
        )
        self.assertEqual(r0.token_ids, [])
        self.assertEqual(r0.monitoring["prompt_token_count"], 3)
        self.assertEqual(r0.monitoring["events"], prompt_events)

        # Chunk 1: output score 0.95 crosses every threshold.
        # - prompt_guard (on="prompt") must NOT fire again.
        # - both_once (on="both", repeat="once", fired on prompt) must NOT fire again.
        # - both_always (on="both", repeat="always") and harm (on="output") DO fire!
        r1 = sess.step(
            [102],
            probe_scores={"harm": [0.95], "prompt_guard": [0.99]},
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=True,
        )
        self.assertEqual(r1.token_ids, [101, 102])
        self.assertEqual(r1.monitoring["events"], {"harm": 0.95, "both_always": 0.95})

    def test_sglang_disaggregated_pd_lazy_meta_info_prompt_handoff(self) -> None:
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["prompt_guard", "both_once", "harm"],
                    "return_probe_scores": False,
                }
            }
        }
        # SGLang Decode starts without precomputed events (they arrive on chunk 0
        # via MetadataBuffers -> meta_info).
        sess = start_monitoring(
            self.mmp_config,
            req,
            n=1,
            cumulative_scores=True,
            disaggregated_decode=True,
        )
        assert sess is not None
        self.assertFalse(sess.return_prompt_probe_scores)

        meta_info = {
            "probe_prompt_events": {
                "prompt_events": {"prompt_guard": 0.88, "both_once": 0.75},
                "fired": ["both_once"],
            }
        }
        ev0, fired0 = extract_prompt_handoff(meta_info)
        r0 = sess.step(
            [201],
            probe_scores={"harm": [0.95], "prompt_guard": [0.0]},
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=False,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r0.token_ids, [201])
        # Chunk 0 carries prefill's prompt events + output harm=0.95,
        # while both_once is NOT overwritten by output 0.95 because it already fired.
        self.assertEqual(
            r0.monitoring["events"],
            {"prompt_guard": 0.88, "both_once": 0.75, "harm": 0.95},
        )

        # Chunk 1: both_once remains suppressed on subsequent output tokens.
        r1 = sess.step(
            [202],
            probe_scores={"harm": [0.95, 0.96], "prompt_guard": [0.0, 0.0]},
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=True,
        )
        self.assertEqual(r1.token_ids, [202])
        self.assertEqual(r1.monitoring["events"], {"harm": 0.96})

    def test_numpy_array_slicing_and_prompt_reduced_parity(self) -> None:
        import numpy as np

        names = ("harm", "prompt_guard")
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "prompt_guard"],
                    "return_probe_scores": False,
                }
            }
        }
        p_full = np.array([[0.0, 0.1], [0.1, 0.85], [0.2, 0.2]], dtype=np.float32)
        p_red = np.nanmax(p_full, axis=0, keepdims=True)
        out0 = np.empty((0, 2), dtype=np.float32)
        out1 = np.array([[0.2, 0.0]], dtype=np.float32)
        out2 = np.array([[0.92, 0.0]], dtype=np.float32)

        # SGLang cumulative (single array & chunk-list) + vLLM delta with prompt_reduced=True.
        for cumulative, p_inputs, o_inputs in (
            (True, [p_red, p_red, p_red], [out0, out1, np.vstack([out1, out2])]),
            (True, [[p_red], [p_red], [p_red]], [[], [out1], [out1, out2]]),
            (False, [p_red, None, None], [out0, out1, out2]),
        ):
            sess = start_monitoring(
                self.mmp_config, req, cumulative_scores=cumulative, probe_names=names
            )
            assert sess is not None
            self.assertTrue(sess.reduce_prompt_probe_scores)
            self.assertTrue(sess.has_new_rows(o_inputs[0], p_inputs[0]))
            r0 = sess.step([101], probe_scores=o_inputs[0], prompt_probe_scores=p_inputs[0], prompt_tokens=3, finished=False)
            self.assertEqual(r0.token_ids, [])
            self.assertAlmostEqual(r0.monitoring["events"]["prompt_guard"], 0.85, places=5)
            r1 = sess.step([102], probe_scores=o_inputs[1], prompt_probe_scores=p_inputs[1], prompt_tokens=3, finished=False)
            self.assertEqual(r1.token_ids, [101])
            self.assertNotIn("events", r1.monitoring)
            self.assertAlmostEqual(r1.monitoring["scores"]["harm"]["values"][0], 0.2, places=5)
            r2 = sess.step([2], probe_scores=o_inputs[2], prompt_probe_scores=p_inputs[2], prompt_tokens=3, finished=True)
            self.assertEqual(r2.token_ids, [102, 2])
            self.assertAlmostEqual(r2.monitoring["events"]["harm"], 0.92, places=5)

        # PrefillMonitorSession works identically with [1, P] reduced and [N, P] full arrays.
        prefill = start_prefill_monitoring(self.mmp_config, req, n=1, probe_names=names)
        assert prefill is not None
        self.assertTrue(prefill.reduce_prompt_probe_scores)
        self.assertEqual(prefill.prompt_monitor_names, ["prompt_guard"])
        ev_red, fired_red = prefill.evaluate_prompt(p_red, prompt_tokens=3)
        ev_full, fired_full = prefill.evaluate_prompt(p_full, prompt_tokens=3)
        self.assertEqual((ev_red, fired_red), (ev_full, fired_full))
        self.assertAlmostEqual(ev_red["prompt_guard"], 0.85, places=5)

    def test_prefill_prompt_monitor_names_selection(self) -> None:
        out_only = {
            "extra_args": {
                "monitoring": {"monitors": ["harm"], "return_probe_scores": False}
            }
        }
        prefill_out = start_prefill_monitoring(self.mmp_config, out_only, n=1)
        assert prefill_out is not None
        self.assertIsNone(prefill_out.prompt_monitor_names)
        self.assertFalse(prefill_out.return_prompt_probe_scores)
        self.assertFalse(prefill_out.reduce_prompt_probe_scores)

        mixed = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["harm", "prompt_guard", "both_once", "both_always"],
                    "return_probe_scores": False,
                }
            }
        }
        prefill_mixed = start_prefill_monitoring(self.mmp_config, mixed, n=1)
        assert prefill_mixed is not None
        self.assertEqual(
            prefill_mixed.prompt_monitor_names,
            ["prompt_guard", "both_once", "both_always"],
        )
        self.assertTrue(prefill_mixed.return_prompt_probe_scores)
        # both_once has repeat="once", so on-device prompt max reduction is disabled.
        self.assertFalse(prefill_mixed.reduce_prompt_probe_scores)

    def test_sglang_pd_prompt_only_zero_token_chunk_and_no_refire(self) -> None:
        import numpy as np

        names = ("harm", "prompt_guard")
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["prompt_guard", "harm"],
                    "return_probe_scores": False,
                }
            }
        }
        prefill = start_prefill_monitoring(self.mmp_config, req, n=1, probe_names=names)
        assert prefill is not None
        self.assertEqual(prefill.prompt_monitor_names, ["prompt_guard"])
        self.assertTrue(prefill.return_prompt_probe_scores)
        self.assertTrue(prefill.reduce_prompt_probe_scores)

        # Prefill evaluates [1, P] reduced prompt scores and writes MetadataBuffers.
        p_red = np.array([[0.1, 0.91]], dtype=np.float32)
        prompt_events, fired = prefill.evaluate_prompt(p_red, prompt_tokens=4)
        self.assertAlmostEqual(prompt_events["prompt_guard"], 0.91, places=5)
        self.assertEqual(fired, [])

        meta_handoff = {
            "probe_prompt_events": {
                "prompt_events": prompt_events,
                "fired": fired,
            }
        }
        decode = start_monitoring(
            self.mmp_config,
            req,
            n=1,
            cumulative_scores=True,
            disaggregated_decode=True,
            probe_names=names,
        )
        assert decode is not None
        self.assertFalse(decode.return_prompt_probe_scores)

        # Zero-token chunk with probe_prompt_events must NOT be skipped.
        ev0, fired0 = extract_prompt_handoff(meta_handoff)
        self.assertTrue(
            decode.has_new_rows(
                [np.empty((0, 2), dtype=np.float32)],
                None,
                has_prompt_handoff=ev0 is not None,
            )
        )
        r0 = decode.step(
            [],
            probe_scores=[np.empty((0, 2), dtype=np.float32)],
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=False,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r0.token_ids, [])
        self.assertEqual(r0.monitoring["prompt_token_count"], 4)
        self.assertAlmostEqual(
            r0.monitoring["events"]["prompt_guard"], 0.91, places=5
        )

        # Subsequent empty chunk repeating meta_info["probe_prompt_events"] is ignored.
        self.assertFalse(
            decode.has_new_rows(
                [np.empty((0, 2), dtype=np.float32)],
                None,
                has_prompt_handoff=ev0 is not None,
            )
        )

        # Output chunks with high prompt_guard score must NOT re-fire on="prompt".
        r1 = decode.step(
            [101],
            probe_scores=[np.empty((0, 2), dtype=np.float32)],
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=False,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r1.token_ids, [])
        self.assertNotIn("events", r1.monitoring)

        r2 = decode.step(
            [102],
            probe_scores=[np.array([[0.2, 0.99]], dtype=np.float32)],
            prompt_probe_scores=None,
            prompt_tokens=4,
            finished=True,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r2.token_ids, [101, 102])
        self.assertNotIn("events", r2.monitoring)

    def test_sglang_pd_both_once_not_fired_on_prefill_fires_once_on_decode(self) -> None:
        import numpy as np

        names = ("harm", "prompt_guard")
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["prompt_guard", "both_once", "harm"],
                    "return_probe_scores": False,
                }
            }
        }
        prefill = start_prefill_monitoring(self.mmp_config, req, n=1, probe_names=names)
        assert prefill is not None
        self.assertEqual(prefill.prompt_monitor_names, ["prompt_guard", "both_once"])
        self.assertFalse(prefill.reduce_prompt_probe_scores)

        # Prompt crosses prompt_guard (0.85 >= 0.8), does NOT cross both_once (0.3 < 0.7).
        p_scores = np.array([[0.1, 0.2], [0.3, 0.85], [0.2, 0.1]], dtype=np.float32)
        prompt_events, fired = prefill.evaluate_prompt(p_scores, prompt_tokens=3)
        self.assertEqual(list(prompt_events.keys()), ["prompt_guard"])
        self.assertEqual(fired, [])

        meta_handoff = {
            "probe_prompt_events": {"prompt_events": prompt_events, "fired": fired}
        }
        decode = start_monitoring(
            self.mmp_config,
            req,
            n=1,
            cumulative_scores=True,
            disaggregated_decode=True,
            probe_names=names,
        )
        assert decode is not None

        ev0, fired0 = extract_prompt_handoff(meta_handoff)
        r0 = decode.step(
            [101],
            probe_scores=[np.empty((0, 2), dtype=np.float32)],
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=False,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r0.token_ids, [])
        self.assertAlmostEqual(
            r0.monitoring["events"]["prompt_guard"], 0.85, places=5
        )
        self.assertNotIn("both_once", r0.monitoring["events"])

        # Output token 0 crosses both_once (0.88 >= 0.7) -> fires on Decode!
        out0 = np.array([[0.88, 0.0]], dtype=np.float32)
        r1 = decode.step(
            [102],
            probe_scores=[out0],
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=False,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r1.token_ids, [101])
        self.assertAlmostEqual(r1.monitoring["events"]["both_once"], 0.88, places=5)
        self.assertAlmostEqual(r1.monitoring["events"]["harm"], 0.88, places=5)

        # Output token 1 also crosses both_once (0.95) -> repeat="once" suppresses it.
        out1 = np.array([[0.95, 0.0]], dtype=np.float32)
        r2 = decode.step(
            [2],
            probe_scores=[out0, out1],
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=True,
            precomputed_prompt_events=ev0,
            precomputed_fired=fired0,
        )
        self.assertEqual(r2.token_ids, [102, 2])
        self.assertNotIn("both_once", r2.monitoring["events"])
        self.assertAlmostEqual(r2.monitoring["events"]["harm"], 0.95, places=5)

    def test_sglang_pd_return_probe_scores_path(self) -> None:
        import numpy as np

        names = ("harm", "prompt_guard")
        req = {
            "extra_args": {
                "monitoring": {
                    "monitors": ["prompt_guard", "harm"],
                    "return_probe_scores": True,
                }
            }
        }
        prefill = start_prefill_monitoring(self.mmp_config, req, n=1, probe_names=names)
        assert prefill is not None
        self.assertTrue(prefill.return_probe_scores)
        self.assertTrue(prefill.return_prompt_probe_scores)
        # return_probe_scores=True disables on-device prompt max reduction.
        self.assertFalse(prefill.reduce_prompt_probe_scores)
        self.assertEqual(prefill.prompt_monitor_names, ["prompt_guard"])

        p_full = np.array([[0.1, 0.2], [0.2, 0.86], [0.3, 0.1]], dtype=np.float32)
        prompt_events, fired = prefill.evaluate_prompt(p_full, prompt_tokens=3)
        self.assertAlmostEqual(prompt_events["prompt_guard"], 0.86, places=5)

        # Case 1: Standard SGLang PD where Decode only gets MetadataBuffers events
        # (prompt_probe_scores=None) + output scores.
        decode = start_monitoring(
            self.mmp_config,
            req,
            n=1,
            cumulative_scores=True,
            disaggregated_decode=True,
            probe_names=names,
        )
        assert decode is not None
        self.assertFalse(decode.return_prompt_probe_scores)
        r0 = decode.step(
            [101],
            probe_scores=[np.empty((0, 2), dtype=np.float32)],
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=False,
            precomputed_prompt_events=prompt_events,
            precomputed_fired=fired,
        )
        self.assertEqual(r0.token_ids, [])
        self.assertAlmostEqual(
            r0.monitoring["events"]["prompt_guard"], 0.86, places=5
        )
        r1 = decode.step(
            [2],
            probe_scores=[np.array([[0.65, 0.05]], dtype=np.float32)],
            prompt_probe_scores=None,
            prompt_tokens=3,
            finished=True,
        )
        self.assertEqual(r1.token_ids, [101, 2])
        self.assertAlmostEqual(r1.monitoring["events"]["harm"], 0.65, places=5)
        self.assertEqual(r1.monitoring["scores"]["harm"]["first_position"], 3)
        self.assertAlmostEqual(
            r1.monitoring["scores"]["harm"]["values"][0], 0.65, places=5
        )

        # Case 2: Decode also receives prompt_probe_scores -> merges prompt scores
        # at first_position=0 ahead of output scores without losing probes/events.
        decode_with_prompt = start_monitoring(
            self.mmp_config,
            req,
            n=1,
            cumulative_scores=True,
            disaggregated_decode=True,
            probe_names=names,
        )
        assert decode_with_prompt is not None
        self.assertTrue(
            decode_with_prompt.has_new_rows(
                [np.empty((0, 2), dtype=np.float32)],
                [p_full],
                has_prompt_handoff=True,
            )
        )
        m0 = decode_with_prompt.step(
            [101, 102],
            probe_scores=[np.array([[0.4, 0.05]], dtype=np.float32)],
            prompt_probe_scores=[p_full],
            prompt_tokens=3,
            finished=False,
            precomputed_prompt_events=prompt_events,
            precomputed_fired=fired,
        )
        self.assertEqual(m0.token_ids, [101])
        self.assertEqual(m0.monitoring["prompt_token_count"], 3)
        self.assertEqual(len(m0.monitoring["probes"]), 2)
        self.assertAlmostEqual(
            m0.monitoring["events"]["prompt_guard"], 0.86, places=5
        )
        self.assertEqual(m0.monitoring["scores"]["harm"]["first_position"], 0)
        self.assertEqual(len(m0.monitoring["scores"]["harm"]["values"]), 4)
        self.assertAlmostEqual(
            m0.monitoring["scores"]["harm"]["values"][0], 0.1, places=5
        )
        self.assertAlmostEqual(
            m0.monitoring["scores"]["harm"]["values"][3], 0.4, places=5
        )


if __name__ == "__main__":
    unittest.main()
