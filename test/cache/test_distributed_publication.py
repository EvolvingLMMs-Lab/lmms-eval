"""A launcher can stop rank zero as soon as another worker raises."""

import os
import random
import sqlite3
import time
from contextlib import ExitStack, closing
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from lmms_eval.caching.response_cache import ResponseCache
from lmms_eval.evaluator import FailedRequestsError, simple_evaluate
from lmms_eval.tasks import TaskManager
from test.eval.test_evaluator_sample_limits import FAILED_REQUEST, _CountingLM, _CountingTask


def _worker(rank, root):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    dist.init_process_group("gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=15))

    class Task(_CountingTask):
        def build_all_requests(self, **kwargs):
            super().build_all_requests(**kwargs)
            self._instances = self._instances[rank::2]

    class Stub(_CountingLM):
        device = "cpu"

        def __str__(self):
            return "stub"

        def generate_until(self, requests):
            return [FAILED_REQUEST if req.doc_id == failed else "answer" for req in requests]

    merge = ResponseCache.merge_shards

    def slow_merge(*args):
        time.sleep(0.4)  # Hold the real merge lock while rank one would otherwise exit.
        return merge(*args)

    rng = random.Random(5)
    faults = [None, "close", "_checkpoint_to_run_dir"]
    rng.shuffle(faults)
    try:
        for step, fault in enumerate(faults):
            failed = rng.randrange(6)
            cache = root / "cache"
            os.environ["LMMS_CACHE_RUN_ID"] = str(step)
            task = Task(f"generation{step}", size=6)
            task.dataset = {"test": task.test_docs()}
            with ExitStack() as stack:
                stack.enter_context(patch.object(ResponseCache, "merge_shards", side_effect=slow_merge))
                if rank and fault:
                    original = getattr(ResponseCache, fault)

                    def fail_after_write(self):
                        original(self)
                        raise OSError(fault)

                    stack.enter_context(patch.object(ResponseCache, fault, fail_after_write))
                with pytest.raises(FailedRequestsError, match=f"generation{step} 1/6"):
                    simple_evaluate(model=Stub(), tasks=[task], task_manager=TaskManager(include_defaults=False), use_cache=str(cache), bootstrap_iters=0, distributed_executor_backend="torchrun")
            assert not task.scored_doc_ids
            assert (cache / f"runs/{step}/.merged").exists()
            assert not (cache / "runs/.merge.lock").exists()
            assert not list(cache.rglob(".cache-*.tmp"))
            assert not list(cache.glob("cache-merge-*"))
            with closing(sqlite3.connect(cache / "cache.db")) as db:
                assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 5 * (step + 1)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_failed_requests_wait_for_publication(tmp_path):
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)
