"""Run explicitly independent document scorers while API generation is in flight."""

import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import BoundedSemaphore

from loguru import logger as eval_logger

from lmms_eval.api.instance import is_failed_request
from lmms_eval.api.reasoning import parse_reasoning_tags_config, strip_reasoning_tags
from lmms_eval.filters.selection import TakeFirstFilter
from lmms_eval.models.model_utils.usage_metrics import has_token_budget, judge_task_context


def prefetchable_judge(scorer):
    """Opt a thread-safe, per-document remote judge into early process_results calls."""
    scorer.supports_judge_prefetch = True
    return scorer


def _eligible(task):
    config = task.config
    filters = getattr(task, "_filters", ())
    return (
        getattr(getattr(config, "process_results", None), "supports_judge_prefetch", False) is True
        and getattr(config, "repeats", 1) == 1
        and not getattr(config, "auto_strip_thinking", False)
        and getattr(config, "filter_list", None) is None
        and len(filters) == 1
        and filters[0].name == "none"
        and len(filters[0].filters) == 1
        and type(filters[0].filters[0]) is TakeFirstFilter
    )


def _score(task_output, doc_id, texts, tags, with_media):
    # Do dataset access and CPU work on the worker, never on the inference event loop.
    task = task_output.task
    docs = task.eval_docs if with_media else task.eval_docs_no_media
    if tags is not None:
        texts = [strip_reasoning_tags(text, tags) for text in texts]
    with judge_task_context(task_output.task_name):
        return texts, task.process_results(docs[doc_id], list(texts))


@contextmanager
def prefetch_judgments(eval_tasks, cli_args, workers, scores, *, drain_phase=None):
    """Yield a nonblocking callback. Unsubmitted documents stay on the normal scoring path."""
    # Early judge calls could otherwise consume the generation token budget.
    if has_token_budget() or os.getenv("API_TYPE", "openai") not in ("openai", "azure"):
        yield None
        return

    # Instance identity is scoped to this evaluation. Task aliases, repeated doc_ids
    # across tasks, and out-of-order responses must not share a score.
    documents = {}
    for output in eval_tasks:
        task = output.task
        if not _eligible(task):
            continue
        tags = parse_reasoning_tags_config(cli_value=getattr(cli_args, "reasoning_tags", None), task_value=getattr(task.config, "reasoning_tags", None))
        groups = defaultdict(list)
        for req in task.instances:
            groups[req.doc_id].append(req)
        for group in groups.values():
            if any(r.request_type != "generate_until" or r.repeats != 1 or (r.metadata or {}).get("__padding_only__") for r in group):
                continue
            keys = tuple(id(r) for r in sorted(group, key=lambda r: r.idx))
            for key in keys:
                documents[key] = (output, keys, tags)

    if not documents:
        yield None
        return

    with_media = getattr(cli_args, "process_with_media", True)
    # Same bound as the evaluator's ordered postprocessing pool. No media in the queue.
    slots = BoundedSemaphore(2 * workers)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lmms-judge")
    parts = {}
    deferred = 0
    started = time.perf_counter()

    def offer(request, text):
        nonlocal deferred
        key = id(request)
        entry = documents.pop(key, None)
        if entry is None or is_failed_request(text):
            return
        output, keys, tags = entry
        parts[key] = text
        if not all(k in parts for k in keys):
            return
        texts = [parts.pop(k) for k in keys]
        if not slots.acquire(blocking=False):
            deferred += 1
            return
        future = executor.submit(_score, output, request.doc_id, texts, tags, with_media)
        future.add_done_callback(lambda _: slots.release())
        scores[keys[0]] = future

    try:
        yield offer
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        generated = time.perf_counter()
        ready = sum(future.done() for future in scores.values())
        with drain_phase if drain_phase is not None else nullcontext():
            executor.shutdown(wait=True)
        eval_logger.info(
            "Judge prefetch: submitted={} ready_at_generation_end={} deferred={} generation_s={:.3f} drain_s={:.3f}",
            len(scores),
            ready,
            deferred,
            generated - started,
            time.perf_counter() - generated,
        )
