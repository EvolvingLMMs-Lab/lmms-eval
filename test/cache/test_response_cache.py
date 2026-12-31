import contextlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lmms_eval.api.instance import Instance
from lmms_eval.caching.fs_detect import FsType
from lmms_eval.caching.response_cache import (
    _SCHEMA_VERSION,
    ResponseCache,
    _extract_content_hash,
    compute_cache_key,
    extract_gen_kwargs,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_instance(request_type, arguments, idx, task_name, doc_id, repeats=1):
    return Instance(request_type=request_type, arguments=arguments, idx=idx, metadata={"task": task_name, "doc_id": doc_id, "repeats": repeats})


def _gen_request(prompt="prompt", doc_id=0, idx=0, task="t", temperature=0.0, do_sample=None, n=None, until=None, repeats=1):
    gk = {"temperature": temperature, "until": until or ["\n"]}
    if do_sample is not None:
        gk["do_sample"] = do_sample
    if n is not None:
        gk["n"] = n
    return _make_instance("generate_until", (prompt, gk, None, doc_id, task, "test"), idx, task, doc_id, repeats)


def _mock_model(responses):
    m = MagicMock()
    m.generate_until = MagicMock(return_value=responses)
    return m


class _CacheTestBase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "rank0.db")
        self.audit_path = os.path.join(self.tmpdir, "rank0.jsonl")

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _open_cache(self, **kwargs):
        return ResponseCache(self.db_path, self.audit_path, **kwargs)

    def _read_audit_lines(self):
        with open(self.audit_path) as f:
            return [json.loads(line) for line in f if line.strip()]


class TestCacheKeyCollision(unittest.TestCase):
    def test_conditional_vs_unconditional_differ(self):
        cond = _make_instance("loglikelihood", ("What is 2+2?", " A) 4", None, 0, "t", "test"), 0, "t", 42)
        uncond = _make_instance("loglikelihood", ("", "A) 4"), 0, "t", 42)
        ch_c, ch_u = _extract_content_hash(cond), _extract_content_hash(uncond)
        self.assertNotEqual(ch_c, ch_u)
        k_c = compute_cache_key("loglikelihood", "t", 42, {}, idx=0, content_hash=ch_c)
        k_u = compute_cache_key("loglikelihood", "t", 42, {}, idx=0, content_hash=ch_u)
        self.assertNotEqual(k_c, k_u)

    def test_different_idx_differ(self):
        k0 = compute_cache_key("loglikelihood", "t", 42, {}, idx=0)
        k1 = compute_cache_key("loglikelihood", "t", 42, {}, idx=1)
        self.assertNotEqual(k0, k1)

    def test_float_int_normalize(self):
        k_f = compute_cache_key("generate_until", "t", 1, {"temperature": 0.0})
        k_i = compute_cache_key("generate_until", "t", 1, {"temperature": 0})
        self.assertEqual(k_f, k_i)

    def test_task_fingerprint_invalidates(self):
        k1 = compute_cache_key("generate_until", "t", 1, {}, task_fingerprint="abc")
        k2 = compute_cache_key("generate_until", "t", 1, {}, task_fingerprint="def")
        self.assertNotEqual(k1, k2)

    def test_model_fingerprint_invalidates(self):
        k1 = compute_cache_key("generate_until", "t", 1, {}, model_fingerprint_hash="model_a")
        k2 = compute_cache_key("generate_until", "t", 1, {}, model_fingerprint_hash="model_b")
        self.assertNotEqual(k1, k2)

    def test_generate_until_same_doc_idx_different_prompt_differ(self):
        r1 = _gen_request("prompt_a", doc_id=7, idx=0, task="t", temperature=0)
        r2 = _gen_request("prompt_b", doc_id=7, idx=0, task="t", temperature=0)
        ch1 = _extract_content_hash(r1)
        ch2 = _extract_content_hash(r2)
        self.assertNotEqual(ch1, ch2)
        k1 = compute_cache_key("generate_until", "t", 7, {"temperature": 0, "until": ["\n"]}, idx=0, content_hash=ch1)
        k2 = compute_cache_key("generate_until", "t", 7, {"temperature": 0, "until": ["\n"]}, idx=0, content_hash=ch2)
        self.assertNotEqual(k1, k2)


class TestExtractGenKwargs(unittest.TestCase):
    def test_simple_model_layout(self):
        gk = extract_gen_kwargs(_gen_request(temperature=0))
        self.assertEqual(gk["temperature"], 0)

    def test_no_dict_returns_empty(self):
        inst = _make_instance("loglikelihood", ("ctx", "continuation"), 0, "t", 1)
        self.assertEqual(extract_gen_kwargs(inst), {})


class TestPoisoningPrevention(unittest.TestCase):
    def test_none_rejected(self):
        self.assertFalse(ResponseCache._is_valid_response(None, "generate_until"))

    def test_empty_string_rejected(self):
        self.assertFalse(ResponseCache._is_valid_response("", "generate_until"))
        self.assertFalse(ResponseCache._is_valid_response("  ", "generate_until"))

    def test_malformed_loglikelihood_rejected(self):
        self.assertFalse(ResponseCache._is_valid_response([0.5], "loglikelihood"))
        self.assertFalse(ResponseCache._is_valid_response("string", "loglikelihood"))

    def test_valid_responses_accepted(self):
        self.assertTrue(ResponseCache._is_valid_response("answer", "generate_until"))
        self.assertTrue(ResponseCache._is_valid_response([0.5, True], "loglikelihood"))

    def test_request_failure_markers_rejected_for_all_tasks(self):
        from lmms_eval.api.instance import GenerationResult

        markers = [
            "[LMMS_EVAL_REQUEST_FAILED after 3 retries] Connection refused",
            "[LMMS_EVAL_BUDGET_EXCEEDED]",
        ]
        for task_name in ("", "gsm8k", "mvbench", "omnicompass_v1"):
            for marker in markers:
                with self.subTest(task_name=task_name, marker=marker):
                    self.assertFalse(ResponseCache._is_valid_response(marker, "generate_until", task_name=task_name))
                    self.assertFalse(ResponseCache._is_valid_response(GenerationResult(text=marker), "generate_until", task_name=task_name))
                    self.assertIsNone(ResponseCache._decode_valid_response(json.dumps(marker), "generate_until", task_name=task_name))

        self.assertTrue(ResponseCache._is_valid_response(GenerationResult(text="answer"), "generate_until", task_name="gsm8k"))

    def test_generation_failed_marker_rejected(self):
        # Emitted by generation_api, cosmos_wm, diffusers_wm_base, magi1_wm and wan2_1_t2i when all retries fail.
        for marker in ("[GENERATION_FAILED] Connection refused", "[GENERATION_FAILED] MAGI-1 produced no output"):
            with self.subTest(marker=marker):
                self.assertFalse(ResponseCache._is_valid_response(marker, "generate_until", task_name="wan_t2v"))
                self.assertIsNone(ResponseCache._decode_valid_response(json.dumps(marker), "generate_until", task_name="wan_t2v"))


# ===========================================================================
# Integration - cache hit/miss
# ===========================================================================


class TestCacheHitMiss(_CacheTestBase):
    def _make_3_det_requests(self, task="mme"):
        return [_gen_request(f"prompt{i}", doc_id=i, task=task) for i in range(3)]

    def test_run1_miss_run2_hit(self):
        model = _mock_model(["a0", "a1", "a2"])
        cache = self._open_cache(model_fingerprint="test_model")
        results = cache.execute(model, "generate_until", self._make_3_det_requests())
        self.assertEqual(results, ["a0", "a1", "a2"])
        model.generate_until.assert_called_once()
        self.assertEqual(cache.get_stats()["hits"], 0)
        self.assertEqual(cache.get_stats()["misses"], 3)
        cache.close()

        model2 = _mock_model([])
        cache2 = self._open_cache(model_fingerprint="test_model")
        results2 = cache2.execute(model2, "generate_until", self._make_3_det_requests())
        self.assertEqual(results2, ["a0", "a1", "a2"])
        model2.generate_until.assert_not_called()
        self.assertEqual(cache2.get_stats()["hits"], 3)
        cache2.close()

    def test_partial_cache_hit(self):
        model = _mock_model(["a0", "a1", "a2"])
        cache = self._open_cache()
        cache.execute(model, "generate_until", self._make_3_det_requests())
        cache.close()

        reqs = self._make_3_det_requests()
        reqs.append(_gen_request("prompt_new", doc_id=99, task="mme"))
        model2 = _mock_model(["a_new"])
        cache2 = self._open_cache()
        results = cache2.execute(model2, "generate_until", reqs)
        self.assertEqual(results, ["a0", "a1", "a2", "a_new"])
        sent = model2.generate_until.call_args[0][0]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].doc_id, 99)
        self.assertEqual(cache2.get_stats()["hits"], 3)
        self.assertEqual(cache2.get_stats()["misses"], 1)
        cache2.close()

    def test_failure_markers_not_cached_and_retried(self):
        from lmms_eval.api.instance import GenerationResult

        reqs = self._make_3_det_requests(task="gsm8k")
        model1 = _mock_model(
            [
                "[LMMS_EVAL_REQUEST_FAILED after 3 retries] Connection refused",
                GenerationResult(text="[LMMS_EVAL_BUDGET_EXCEEDED]"),
                "42",
            ]
        )
        cache1 = self._open_cache(model_fingerprint="test_model")
        results1 = cache1.execute(model1, "generate_until", reqs)
        self.assertEqual(results1[0], "[LMMS_EVAL_REQUEST_FAILED after 3 retries] Connection refused")
        self.assertIsInstance(results1[1], GenerationResult)
        self.assertEqual(results1[2], "42")
        self.assertEqual(cache1.get_stats()["misses"], 3)
        cache1.close()

        model2 = _mock_model(["retried_0", "retried_1"])
        cache2 = self._open_cache(model_fingerprint="test_model")
        results2 = cache2.execute(model2, "generate_until", reqs)
        self.assertEqual(results2, ["retried_0", "retried_1", "42"])
        sent = model2.generate_until.call_args[0][0]
        self.assertEqual([r.doc_id for r in sent], [0, 1])
        self.assertEqual(cache2.get_stats()["hits"], 1)
        self.assertEqual(cache2.get_stats()["misses"], 2)
        cache2.close()

    def test_same_doc_idx_different_prompts_do_not_collide(self):
        reqs = [
            _gen_request("prompt_a", doc_id=42, idx=0, task="mme"),
            _gen_request("prompt_b", doc_id=42, idx=0, task="mme"),
        ]
        model = _mock_model(["answer_a", "answer_b"])
        cache = self._open_cache()
        results = cache.execute(model, "generate_until", reqs)
        self.assertEqual(results, ["answer_a", "answer_b"])
        self.assertEqual(cache.get_stats()["misses"], 2)
        cache.close()

        model2 = _mock_model([])
        cache2 = self._open_cache()
        results2 = cache2.execute(model2, "generate_until", reqs)
        self.assertEqual(results2, ["answer_a", "answer_b"])
        model2.generate_until.assert_not_called()
        self.assertEqual(cache2.get_stats()["hits"], 2)
        cache2.close()


# ===========================================================================
# Integration - non-deterministic requests must bypass cache
# ===========================================================================


class TestNonDeterministicBypass(_CacheTestBase):
    def test_skipped_on_positive_temperature(self):
        model = _mock_model(["stochastic_answer"])
        cache = self._open_cache()
        results = cache.execute(model, "generate_until", [_gen_request(temperature=0.7)])
        self.assertEqual(results, ["stochastic_answer"])
        self.assertEqual(cache.get_stats()["skipped_non_deterministic"], 1)
        self.assertEqual(cache.get_stats()["total_cached_entries"], 0)
        cache.close()

    def test_temp_positive_repeats_all_bypass(self):
        reqs = [_gen_request(temperature=0.7, repeats=3)] * 3
        model = _mock_model(["ans_0", "ans_1", "ans_2"])
        cache = self._open_cache()
        results = cache.execute(model, "generate_until", reqs)
        self.assertEqual(results, ["ans_0", "ans_1", "ans_2"])
        self.assertEqual(len(model.generate_until.call_args[0][0]), 3)
        self.assertEqual(cache.get_stats()["skipped_non_deterministic"], 3)
        self.assertEqual(cache.get_stats()["total_cached_entries"], 0)
        cache.close()

    def test_temp_zero_repeats_all_hit_same_entry(self):
        base = _gen_request(temperature=0, repeats=3)
        model = _mock_model(["deterministic_answer"])
        cache = self._open_cache()
        cache.execute(model, "generate_until", [base])
        cache.close()

        model2 = _mock_model([])
        cache2 = self._open_cache()
        results = cache2.execute(model2, "generate_until", [base] * 3)
        self.assertEqual(results, ["deterministic_answer"] * 3)
        model2.generate_until.assert_not_called()
        self.assertEqual(cache2.get_stats()["hits"], 3)
        cache2.close()

    def test_do_sample_repeats_bypass(self):
        reqs = [_gen_request(temperature=0, do_sample=True, repeats=3)] * 3
        model = _mock_model(["s0", "s1", "s2"])
        cache = self._open_cache()
        results = cache.execute(model, "generate_until", reqs)
        self.assertEqual(results, ["s0", "s1", "s2"])
        self.assertEqual(len(model.generate_until.call_args[0][0]), 3)
        self.assertEqual(cache.get_stats()["skipped_non_deterministic"], 3)
        self.assertEqual(cache.get_stats()["total_cached_entries"], 0)
        cache.close()

    def test_no_cross_run_poisoning(self):
        model = _mock_model(["run1_answer"])
        cache = self._open_cache()
        cache.execute(model, "generate_until", [_gen_request(temperature=0.7)])
        self.assertEqual(cache.get_stats()["total_cached_entries"], 0)
        cache.close()

        model2 = _mock_model(["run2_answer"])
        cache2 = self._open_cache()
        results = cache2.execute(model2, "generate_until", [_gen_request(temperature=0.7)])
        self.assertEqual(results, ["run2_answer"])
        model2.generate_until.assert_called_once()
        self.assertEqual(cache2.get_stats()["total_cached_entries"], 0)
        cache2.close()


# ===========================================================================
# Integration - JSONL audit log observability
# ===========================================================================


class TestAuditLogObservability(_CacheTestBase):
    def test_nondeterministic_responses_logged(self):
        reqs = [_gen_request(f"p{i}", doc_id=i, temperature=0.9) for i in range(2)]
        model = _mock_model(["stoch_0", "stoch_1"])
        cache = self._open_cache()
        cache.execute(model, "generate_until", reqs)
        self.assertEqual(cache.get_stats()["total_cached_entries"], 0)
        cache.close()

        lines = self._read_audit_lines()
        self.assertEqual(len(lines), 2)
        self.assertFalse(lines[0]["deterministic"])
        self.assertFalse(lines[1]["deterministic"])
        self.assertEqual(json.loads(lines[0]["response"]), "stoch_0")
        self.assertEqual(json.loads(lines[1]["response"]), "stoch_1")

    def test_deterministic_responses_logged(self):
        model = _mock_model(["det_answer"])
        cache = self._open_cache(model_fingerprint="model_v1", task_fingerprints={"t": "task_fp_v1"})
        cache.execute(model, "generate_until", [_gen_request(temperature=0)])
        self.assertEqual(cache.get_stats()["total_cached_entries"], 1)
        cache.close()

        lines = self._read_audit_lines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["deterministic"])
        self.assertEqual(json.loads(lines[0]["response"]), "det_answer")
        self.assertNotEqual(lines[0]["cache_key"], "")
        self.assertEqual(lines[0]["fingerprint_schema_version"], _SCHEMA_VERSION)
        self.assertIn("model_fingerprint_hash", lines[0])
        self.assertIn("task_fingerprint", lines[0])
        self.assertIn("content_hash", lines[0])

    def test_mixed_all_logged(self):
        reqs = [
            _gen_request("p1", doc_id=0, temperature=0),
            _gen_request("p2", doc_id=1, temperature=0.8),
        ]
        model = _mock_model(["det", "stoch"])
        cache = self._open_cache()
        cache.execute(model, "generate_until", reqs)
        cache.close()

        lines = self._read_audit_lines()
        self.assertEqual(len(lines), 2)
        det_lines = [line_record for line_record in lines if line_record["deterministic"]]
        nondet_lines = [line_record for line_record in lines if not line_record["deterministic"]]
        self.assertEqual(len(det_lines), 1)
        self.assertEqual(len(nondet_lines), 1)


# ===========================================================================
# Integration - crash recovery via JSONL replay
# ===========================================================================


class TestCrashRecovery(_CacheTestBase):
    def test_invalid_responses_stay_observable_but_are_not_recovered(self):
        requests = [_gen_request(doc_id=i) for i in range(3)]
        cache = self._open_cache()
        try:
            self.assertEqual(cache.execute(_mock_model([None, "", "  "]), "generate_until", requests), [None, "", "  "])
            self.assertEqual(cache.get_stats()["total_cached_entries"], 0)
        finally:
            cache.close()

        records = self._read_audit_lines()
        self.assertEqual([json.loads(rec["response"]) for rec in records], [None, "", "  "])
        self.assertTrue(all(rec["deterministic"] and not rec["cache_key"] for rec in records))
        cache = self._open_cache()
        try:
            model = _mock_model(["retry0", "retry1", "retry2"])
            self.assertEqual(cache.execute(model, "generate_until", requests), ["retry0", "retry1", "retry2"])
            model.generate_until.assert_called_once()
        finally:
            cache.close()

    def test_legacy_audit_skips_invalid_rows_and_recovers_later_valid_rows(self):
        # Old writers assigned cache keys to invalid responses as well.
        rows = [
            ("generate_until", "null"),
            ("generate_until", '""'),
            ("generate_until", '"  "'),
            ("loglikelihood", "[0.5]"),
            ("generate_until", "truncated-json"),
            ("generate_until", '"recovered"'),
            ("loglikelihood", "[0.5, true]"),
        ]
        with open(self.audit_path, "w") as audit:
            for request_type, response in rows:
                audit.write(json.dumps({"cache_key": request_type, "deterministic": True, "request_type": request_type, "task_name": "t", "doc_id": 0, "response": response}) + "\n")
        cache = self._open_cache()
        try:
            self.assertEqual(cache.get_stats()["total_cached_entries"], 2)
            self.assertEqual(cache._lookup("generate_until"), "recovered")
            self.assertEqual(cache._lookup("loglikelihood"), [0.5, True])
        finally:
            cache.close()

    def test_existing_invalid_database_rows_are_misses(self):
        for request_type, response in [("generate_until", ""), ("generate_until", "  "), ("generate_until", None), ("loglikelihood", [0.5])]:
            with self.subTest(request_type=request_type, response=response):
                cache = self._open_cache()
                try:
                    cache._store("legacy", request_type, "t", 0, 0, {}, response)
                    self.assertIsNone(cache._lookup("legacy"))
                    cache.db.execute("UPDATE responses SET response = ? WHERE cache_key = ?", ("truncated-json", "legacy"))
                    cache.db.commit()
                    self.assertIsNone(cache._lookup("legacy"))
                finally:
                    cache.close()

    def test_invalid_local_row_falls_through_to_valid_shared_cache(self):
        shared_path = os.path.join(self.tmpdir, "shared.db")
        shared = ResponseCache(shared_path, os.path.join(self.tmpdir, "shared.jsonl"))
        try:
            shared._store("valid", "generate_until", "t", 0, 0, {}, "shared-answer")
            shared._store("invalid", "generate_until", "t", 1, 0, {}, "")
        finally:
            shared.close()
        cache = self._open_cache(shared_db_path=shared_path)
        try:
            cache._store("valid", "generate_until", "t", 0, 0, {}, "")
            self.assertEqual(cache._lookup("valid"), "shared-answer")
            self.assertIsNone(cache._lookup("invalid"))
            self.assertEqual(cache.get_stats()["hits_shared"], 1)
        finally:
            cache.close()

    def test_valid_audit_repairs_invalid_existing_database_row(self):
        cache = self._open_cache()
        try:
            cache._store("retry", "generate_until", "t", 0, 0, {}, "")
            cache._log_to_audit("generate_until", "t", 0, 0, {}, "recovered", cache_key="retry")
        finally:
            cache.close()
        cache = self._open_cache()
        try:
            self.assertEqual(cache._lookup("retry"), "recovered")
        finally:
            cache.close()

    def test_retry_repairs_shared_cache_after_merge(self):
        request = _gen_request()
        shared_path = os.path.join(self.tmpdir, "shared.db")
        key = compute_cache_key("generate_until", "t", 0, extract_gen_kwargs(request), content_hash=_extract_content_hash(request))
        shared = ResponseCache(shared_path, os.path.join(self.tmpdir, "shared.jsonl"))
        try:
            shared._store(key, "generate_until", "t", 0, 0, {}, "")
            shared._store("preserve", "generate_until", "t", 1, 0, {}, "original")
        finally:
            shared.close()
        cache = self._open_cache(shared_db_path=shared_path)
        try:
            self.assertEqual(cache.execute(_mock_model(["retry"]), "generate_until", [request]), ["retry"])
            cache._store("preserve", "generate_until", "t", 1, 0, {}, "replacement")
            cache._store("invalid", "generate_until", "t", 2, 0, {}, "")
        finally:
            cache.close()
        self.assertEqual(ResponseCache.merge_shards([self.db_path], shared_path), 1)
        fresh = ResponseCache(os.path.join(self.tmpdir, "fresh.db"), os.path.join(self.tmpdir, "fresh.jsonl"), shared_db_path=shared_path)
        try:
            model = _mock_model([])
            self.assertEqual(fresh.execute(model, "generate_until", [request]), ["retry"])
            model.generate_until.assert_not_called()
            self.assertEqual(fresh._lookup("preserve"), "original")
            self.assertIsNone(fresh._lookup("invalid"))
        finally:
            fresh.close()

    def test_jsonl_replay_after_simulated_crash(self):
        model = _mock_model(["crash_answer"])
        req = _gen_request(temperature=0)
        cache = self._open_cache()
        cache.execute(model, "generate_until", [req])

        cache._audit_file.close()
        os.remove(self.db_path)
        for suffix in ("-wal", "-shm"):
            p = self.db_path + suffix
            if os.path.exists(p):
                os.remove(p)

        cache2 = self._open_cache()
        key = compute_cache_key(
            "generate_until",
            "t",
            0,
            {"temperature": 0, "until": ["\n"]},
            idx=0,
            content_hash=_extract_content_hash(req),
        )
        self.assertEqual(cache2._lookup(key), "crash_answer")
        cache2.close()


# ===========================================================================
# Integration - multi-rank isolation and shard merging
# ===========================================================================


class TestMultiRankIsolation(_CacheTestBase):
    def test_separate_ranks_write_independently(self):
        db0 = os.path.join(self.tmpdir, "rank0.db")
        audit0 = os.path.join(self.tmpdir, "rank0.jsonl")
        db1 = os.path.join(self.tmpdir, "rank1.db")
        audit1 = os.path.join(self.tmpdir, "rank1.jsonl")

        cache0 = ResponseCache(db0, audit0, model_fingerprint="model_A")
        cache0.execute(_mock_model(["r0_a0", "r0_a1"]), "generate_until", [_gen_request(f"p{i}", doc_id=i) for i in range(2)])
        self.assertEqual(cache0.get_stats()["total_cached_entries"], 2)
        cache0.close()

        cache1 = ResponseCache(db1, audit1, model_fingerprint="model_A")
        cache1.execute(_mock_model(["r1_a2", "r1_a3"]), "generate_until", [_gen_request(f"p{i}", doc_id=i) for i in range(2, 4)])
        self.assertEqual(cache1.get_stats()["total_cached_entries"], 2)
        cache1.close()

        cache0_reopen = ResponseCache(db0, audit0)
        self.assertEqual(cache0_reopen.get_stats()["total_cached_entries"], 2)
        cache0_reopen.close()

    def test_merge_shards_combines_ranks(self):
        db0 = os.path.join(self.tmpdir, "rank0.db")
        audit0 = os.path.join(self.tmpdir, "rank0.jsonl")
        db1 = os.path.join(self.tmpdir, "rank1.db")
        audit1 = os.path.join(self.tmpdir, "rank1.jsonl")

        cache0 = ResponseCache(db0, audit0)
        cache0.execute(_mock_model(["a0"]), "generate_until", [_gen_request("p0", doc_id=0)])
        cache0.close()

        cache1 = ResponseCache(db1, audit1)
        cache1.execute(_mock_model(["a1"]), "generate_until", [_gen_request("p1", doc_id=1)])
        cache1.close()

        merged_path = os.path.join(self.tmpdir, "merged.db")
        ResponseCache.merge_shards([db0, db1], merged_path)

        merged_db = sqlite3.connect(merged_path)
        count = merged_db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        self.assertEqual(count, 2)
        merged_db.close()

    def test_merge_shards_deduplicates_overlapping_keys(self):
        db0 = os.path.join(self.tmpdir, "rank0.db")
        audit0 = os.path.join(self.tmpdir, "rank0.jsonl")
        db1 = os.path.join(self.tmpdir, "rank1.db")
        audit1 = os.path.join(self.tmpdir, "rank1.jsonl")

        req = _gen_request("same_prompt", doc_id=0)
        cache0 = ResponseCache(db0, audit0)
        cache0.execute(_mock_model(["answer"]), "generate_until", [req])
        cache0.close()

        cache1 = ResponseCache(db1, audit1)
        cache1.execute(_mock_model(["answer"]), "generate_until", [req])
        cache1.close()

        merged_path = os.path.join(self.tmpdir, "merged.db")
        ResponseCache.merge_shards([db0, db1], merged_path)

        merged_db = sqlite3.connect(merged_path)
        count = merged_db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        self.assertEqual(count, 1)
        merged_db.close()


# ===========================================================================
# Integration - layered cache roots
# ===========================================================================


class TestCreateAndFinalize(_CacheTestBase):
    """Tests for the new ResponseCache.create() / finalize() lifecycle API."""

    def _mock_utils(self):
        """Patch lmms_eval.utils imports used by create()."""
        return patch.multiple(
            "lmms_eval.utils",
            hash_string=lambda s: "h" + s[:15].ljust(15, "0"),
            simple_parse_args_string=lambda s: {"raw": s},
            get_lmms_eval_cache_version=lambda: "test-v1",
            create=True,
        )

    def test_create_sets_up_run_directory(self):
        cache_root = os.path.join(self.tmpdir, "cache")
        with (
            patch.dict(os.environ, {"LMMS_CACHE_RUN_ID": "job-100"}, clear=False),
            self._mock_utils(),
            patch("lmms_eval.caching.response_cache.detect_fs_type", return_value=FsType.LOCAL),
        ):
            rc = ResponseCache.create(cache_root, model="test_model", world_size=4, global_rank=2)

        self.assertEqual(rc._cache_root, cache_root)
        self.assertEqual(rc._run_id, "job-100")
        self.assertEqual(rc._global_rank, 2)
        self.assertEqual(rc._world_size, 4)
        self.assertFalse(rc._use_scratch)
        self.assertTrue(os.path.isdir(os.path.join(cache_root, "runs", "job-100")))
        self.assertIn("rank_2.db", rc.db_path)
        rc.close()

    def test_create_with_db_suffix_normalizes_to_directory(self):
        cache_root = os.path.join(self.tmpdir, "cache")
        os.makedirs(cache_root, exist_ok=True)
        db_path = os.path.join(cache_root, "cache.db")
        with (
            patch.dict(os.environ, {"LMMS_CACHE_RUN_ID": "job-db"}, clear=False),
            self._mock_utils(),
            patch("lmms_eval.caching.response_cache.detect_fs_type", return_value=FsType.LOCAL),
        ):
            rc = ResponseCache.create(db_path, model="m", world_size=1, global_rank=0)

        self.assertEqual(rc._cache_root, cache_root)
        rc.close()

    def test_named_cache_preserves_legacy_root(self) -> None:
        root = Path(self.tmpdir)
        for path, answer, expected in [
            (root, "old", "old"),
            (root / "a.db", "A", "A"),
            (root / "b.db", "B", "B"),
            (root / "a.db", "changed", "A"),
            (root / "cache.db", "changed", "old"),
        ]:
            with patch("lmms_eval.caching.response_cache.eval_logger.warning") as warn:
                cache = ResponseCache.create(str(path), model="same")
            result = cache.execute(_mock_model([answer]), "generate_until", [_gen_request()])
            cache.finalize(success=True)
            self.assertEqual(result, [expected])
            if answer == "A":
                warn.assert_called_once()
                self.assertIn(f"--use_cache {root / 'cache.db'}", warn.call_args.args[0])

    def test_named_cache_isolates_remote_rank_shards(self) -> None:
        root = Path(self.tmpdir) / "remote"
        scratch = Path(self.tmpdir) / "scratch"
        scratch.mkdir()
        with (
            patch.dict(os.environ, {"LMMS_CACHE_RUN_ID": "same-job"}),
            patch("lmms_eval.caching.response_cache.detect_fs_type", side_effect=lambda path: FsType.REMOTE if Path(path).is_relative_to(root) else FsType.LOCAL),
            patch("lmms_eval.caching.response_cache.find_local_scratch", return_value=str(scratch)),
        ):
            for rank in (1, 0):
                for name in ("a", "b"):
                    cache = ResponseCache.create(str(root / f"{name}.db"), model="same", world_size=2, global_rank=rank)
                    self.assertIn(scratch, Path(cache.db_path).parents)
                    result = cache.execute(_mock_model([name]), "generate_until", [_gen_request(doc_id=rank)])
                    cache.finalize(success=True, dist_backend="none")
                    self.assertEqual(result, [name])

            for name in ("a", "b"):
                audit = (root / f"{name}.audit.jsonl").read_text().splitlines()
                self.assertEqual(len(audit), 2)
                with patch.dict(os.environ, {"LMMS_CACHE_RUN_ID": "replay"}):
                    cache = ResponseCache.create(str(root / f"{name}.db"), model="same")
                with contextlib.closing(cache):
                    self.assertEqual(cache.execute(_mock_model([]), "generate_until", [_gen_request(doc_id=i) for i in range(2)]), [name, name])

    def test_create_remote_uses_scratch(self):
        cache_root = os.path.join(self.tmpdir, "remote_cache")
        scratch_root = os.path.join(self.tmpdir, "scratch")
        os.makedirs(scratch_root, exist_ok=True)
        with (
            patch.dict(os.environ, {"LMMS_CACHE_RUN_ID": "job-remote"}, clear=False),
            self._mock_utils(),
            patch("lmms_eval.caching.response_cache.detect_fs_type", side_effect=lambda path: FsType.REMOTE if str(path).startswith(cache_root) else FsType.LOCAL),
            patch("lmms_eval.caching.response_cache.find_local_scratch", return_value=scratch_root),
        ):
            rc = ResponseCache.create(cache_root, model="m", world_size=2, global_rank=1)

        self.assertTrue(rc._use_scratch)
        self.assertIn(scratch_root, rc.db_path)
        self.assertIsNotNone(rc._remote_rank_db)
        self.assertIn("rank_1.db", rc._remote_rank_db)
        rc.close()

    def test_finalize_merges_rank_dbs_into_root(self):
        cache_root = os.path.join(self.tmpdir, "finalize_test")
        run_dir = os.path.join(cache_root, "runs", "job-merge")
        os.makedirs(run_dir, exist_ok=True)

        # Simulate rank 0 writing data
        rank_db = os.path.join(run_dir, "rank_0.db")
        rank_audit = os.path.join(run_dir, "rank_0.audit.jsonl")
        cache = ResponseCache(rank_db, rank_audit, model_fingerprint="model_A")
        cache.execute(_mock_model(["answer"]), "generate_until", [_gen_request("prompt", doc_id=7)])

        # Set finalize metadata (normally done by create())
        cache._cache_root = cache_root
        cache._run_id = "job-merge"
        cache._run_dir = run_dir
        cache._global_rank = 0
        cache._world_size = 1
        cache._use_scratch = False
        cache._remote_rank_db = None
        cache._remote_rank_audit = None

        cache.finalize(success=True, dist_backend="none")

        # Verify root cache.db was created with merged data
        target_db = os.path.join(cache_root, "cache.db")
        self.assertTrue(os.path.exists(target_db))

        root_cache = ResponseCache(target_db, os.path.join(cache_root, "cache.audit.jsonl"), model_fingerprint="model_A")
        results = root_cache.execute(_mock_model([]), "generate_until", [_gen_request("prompt", doc_id=7)])
        self.assertEqual(results, ["answer"])
        self.assertEqual(root_cache.get_stats()["hits"], 1)
        root_cache.close()

        # Verify ready/merged markers
        self.assertTrue(os.path.exists(os.path.join(run_dir, ".ready")))
        self.assertTrue(os.path.exists(os.path.join(run_dir, ".merged")))

    def test_finalize_multi_rank_merge(self):
        cache_root = os.path.join(self.tmpdir, "multirank")
        run_dir = os.path.join(cache_root, "runs", "job-multi")
        os.makedirs(run_dir, exist_ok=True)

        # Rank 0 writes doc 0-1
        db0 = os.path.join(run_dir, "rank_0.db")
        audit0 = os.path.join(run_dir, "rank_0.audit.jsonl")
        c0 = ResponseCache(db0, audit0, model_fingerprint="model_A")
        c0.execute(_mock_model(["a0", "a1"]), "generate_until", [_gen_request(f"p{i}", doc_id=i) for i in range(2)])
        c0.close()

        # Rank 1 writes doc 2-3
        db1 = os.path.join(run_dir, "rank_1.db")
        audit1 = os.path.join(run_dir, "rank_1.audit.jsonl")
        c1 = ResponseCache(db1, audit1, model_fingerprint="model_A")
        c1.execute(_mock_model(["a2", "a3"]), "generate_until", [_gen_request(f"p{i}", doc_id=i) for i in range(2, 4)])
        c1.close()

        # Create a rank-0 instance with finalize metadata and call finalize
        finalize_cache = ResponseCache(db0, audit0, model_fingerprint="model_A")
        finalize_cache._cache_root = cache_root
        finalize_cache._run_id = "job-multi"
        finalize_cache._run_dir = run_dir
        finalize_cache._global_rank = 0
        finalize_cache._world_size = 2
        finalize_cache._use_scratch = False
        finalize_cache._remote_rank_db = None
        finalize_cache._remote_rank_audit = None
        finalize_cache.finalize(success=True, dist_backend="none")

        # Verify all 4 entries merged into root
        target_db = os.path.join(cache_root, "cache.db")
        merged_db = sqlite3.connect(target_db)
        count = merged_db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        self.assertEqual(count, 4)
        merged_db.close()

    def test_close_error_still_reaches_publication_barriers(self) -> None:
        cache = ResponseCache.create(os.path.join(self.tmpdir, "close"), model="model_A", world_size=2, global_rank=1)
        accelerator = MagicMock()
        with patch.object(cache, "close", side_effect=OSError("close failed")), self.assertRaisesRegex(OSError, "close failed"):
            cache.finalize(success=True, accelerator=accelerator)
        self.assertEqual(accelerator.wait_for_everyone.call_count, 2)
        cache.close()

    def test_checkpoint_error_still_reaches_publication_barrier(self) -> None:
        cache = ResponseCache.create(os.path.join(self.tmpdir, "checkpoint"), model="model_A", world_size=2)
        accelerator = MagicMock()
        with patch.object(cache, "_checkpoint_to_run_dir", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            cache.finalize(success=True, accelerator=accelerator)

        self.assertEqual(accelerator.wait_for_everyone.call_count, 2)
        self.assertIsNone(cache.db)
        self.assertFalse(os.path.exists(os.path.join(cache._run_dir, ".ready")))

    def test_finalize_does_not_publish_after_a_failed_barrier(self) -> None:
        cache_root = os.path.join(self.tmpdir, "missing_rank")
        cache = ResponseCache.create(cache_root, model="model_A", world_size=2)
        cache.execute(_mock_model(["answer"]), "generate_until", [_gen_request("prompt")])
        accelerator = MagicMock()
        accelerator.wait_for_everyone.side_effect = RuntimeError("rank did not finish")

        with self.assertRaisesRegex(RuntimeError, "rank did not finish"):
            cache.finalize(success=True, accelerator=accelerator)

        accelerator.wait_for_everyone.assert_called_once_with()
        self.assertIsNone(cache.db)
        self.assertFalse(os.path.exists(os.path.join(cache._run_dir, ".ready")))
        self.assertFalse(os.path.exists(os.path.join(cache_root, "cache.db")))

    def test_finalize_skips_merge_on_failure(self):
        cache_root = os.path.join(self.tmpdir, "fail_test")
        run_dir = os.path.join(cache_root, "runs", "job-fail")
        os.makedirs(run_dir, exist_ok=True)

        rank_db = os.path.join(run_dir, "rank_0.db")
        rank_audit = os.path.join(run_dir, "rank_0.audit.jsonl")
        cache = ResponseCache(rank_db, rank_audit, model_fingerprint="model_A")
        cache.execute(_mock_model(["answer"]), "generate_until", [_gen_request("prompt", doc_id=0)])

        cache._cache_root = cache_root
        cache._run_id = "job-fail"
        cache._run_dir = run_dir
        cache._global_rank = 0
        cache._world_size = 1
        cache._use_scratch = False
        cache._remote_rank_db = None
        cache._remote_rank_audit = None

        cache.finalize(success=False, dist_backend="none")

        # Root cache.db should NOT have been created
        target_db = os.path.join(cache_root, "cache.db")
        self.assertFalse(os.path.exists(target_db))


# ===========================================================================
# Integration - model fingerprint isolation
# ===========================================================================


class TestModelFingerprintIsolation(_CacheTestBase):
    def test_fingerprint_stored_in_meta(self):
        cache = self._open_cache(model_fingerprint="model_A|args_A")
        row = cache.db.execute("SELECT value FROM meta WHERE key = 'model_fingerprint'").fetchone()
        self.assertEqual(row[0], "model_A|args_A")
        cache.close()

    def test_different_models_use_separate_db_files(self):
        db_a = os.path.join(self.tmpdir, "model_a.db")
        audit_a = os.path.join(self.tmpdir, "model_a.jsonl")
        db_b = os.path.join(self.tmpdir, "model_b.db")
        audit_b = os.path.join(self.tmpdir, "model_b.jsonl")

        cache_a = ResponseCache(db_a, audit_a, model_fingerprint="model_A")
        cache_a.execute(_mock_model(["answer_A"]), "generate_until", [_gen_request("prompt", doc_id=0)])
        self.assertEqual(cache_a.get_stats()["total_cached_entries"], 1)
        cache_a.close()

        model_b = _mock_model(["answer_B"])
        cache_b = ResponseCache(db_b, audit_b, model_fingerprint="model_B")
        results = cache_b.execute(model_b, "generate_until", [_gen_request("prompt", doc_id=0)])
        self.assertEqual(results, ["answer_B"])
        model_b.generate_until.assert_called_once()
        self.assertEqual(cache_b.get_stats()["hits"], 0)
        self.assertEqual(cache_b.get_stats()["misses"], 1)
        cache_b.close()

    def test_fingerprint_hash_and_schema_stored_in_meta(self):
        cache = self._open_cache(model_fingerprint="model_A|args_A")
        hash_row = cache.db.execute("SELECT value FROM meta WHERE key = 'model_fingerprint_hash'").fetchone()
        schema_row = cache.db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        self.assertIsNotNone(hash_row)
        self.assertEqual(len(hash_row[0]), 16)
        self.assertEqual(schema_row[0], str(_SCHEMA_VERSION))
        cache.close()


# ===========================================================================
# Integration - stats accuracy across lifecycle
# ===========================================================================


class TestStatsAccuracy(_CacheTestBase):
    def test_total_cached_entries_across_close_reopen(self):
        cache = self._open_cache()
        reqs = [_gen_request(f"p{i}", doc_id=i) for i in range(5)]
        cache.execute(_mock_model([f"a{i}" for i in range(5)]), "generate_until", reqs)
        self.assertEqual(cache.get_stats()["total_cached_entries"], 5)
        cache.close()

        cache2 = self._open_cache()
        self.assertEqual(cache2.get_stats()["total_cached_entries"], 5)
        new_reqs = [_gen_request(f"p{i}", doc_id=i) for i in range(5, 7)]
        cache2.execute(_mock_model(["a5", "a6"]), "generate_until", new_reqs)
        self.assertEqual(cache2.get_stats()["total_cached_entries"], 7)
        cache2.close()

        cache3 = self._open_cache()
        self.assertEqual(cache3.get_stats()["total_cached_entries"], 7)
        cache3.close()

    def test_hit_miss_counters_reset_on_new_instance(self):
        cache = self._open_cache()
        cache.execute(_mock_model(["a0"]), "generate_until", [_gen_request(temperature=0)])
        self.assertEqual(cache.get_stats()["misses"], 1)
        cache.close()

        cache2 = self._open_cache()
        self.assertEqual(cache2.get_stats()["hits"], 0)
        self.assertEqual(cache2.get_stats()["misses"], 0)
        self.assertEqual(cache2.get_stats()["skipped_non_deterministic"], 0)
        cache2.close()


# ===========================================================================
# Integration - large batch sanity
# NOTE: loglikelihood execute flow is NOT covered by these tests.
# ===========================================================================


class TestLargeBatchSanity(_CacheTestBase):
    def test_1000_requests_write_and_read(self):
        n = 1000
        reqs = [_gen_request(f"prompt_{i}", doc_id=i) for i in range(n)]
        responses = [f"answer_{i}" for i in range(n)]

        model = _mock_model(responses)
        cache = self._open_cache()
        t0 = time.monotonic()
        results = cache.execute(model, "generate_until", reqs)
        elapsed_write = time.monotonic() - t0
        self.assertEqual(len(results), n)
        self.assertEqual(cache.get_stats()["total_cached_entries"], n)
        cache.close()

        model2 = _mock_model([])
        cache2 = self._open_cache()
        t0 = time.monotonic()
        results2 = cache2.execute(model2, "generate_until", reqs)
        elapsed_read = time.monotonic() - t0
        self.assertEqual(results2, responses)
        model2.generate_until.assert_not_called()
        self.assertEqual(cache2.get_stats()["hits"], n)
        self.assertLess(elapsed_write, 10.0)
        self.assertLess(elapsed_read, 10.0)
        cache2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
