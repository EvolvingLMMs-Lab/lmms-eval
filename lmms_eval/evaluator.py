import base64
import collections
import copy
import itertools
import json
import mimetypes
import os
import random
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, List, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from loguru import logger as eval_logger
from tqdm import tqdm

# Increase default torch.distributed process group timeout from 30 min to 24 hours.
# With dp=16 across 2 nodes, workload imbalance causes fast ranks to finish hours
# before slow ranks (e.g. 1h24m vs 4h24m).  3h was not enough — increase to 24h.
torch.distributed.distributed_c10d.default_pg_timeout = timedelta(hours=24)

import lmms_eval.api  # noqa: E402
import lmms_eval.api.metrics  # noqa: E402
import lmms_eval.api.registry  # noqa: E402
from lmms_eval import models  # noqa: E402
from lmms_eval.api.instance import Instance, is_failed_request, unwrap_generation_output  # noqa: E402
from lmms_eval.api.judge_prefetch import prefetch_judgments  # noqa: E402
from lmms_eval.api.reasoning import parse_reasoning_tags_config, strip_reasoning_tags  # noqa: E402
from lmms_eval.api.task import Task  # noqa: E402
from lmms_eval.baselines import (  # noqa: E402
    get_baseline_display_name,
    load_baseline,
)
from lmms_eval.baselines.comparison import (  # noqa: E402
    compare_with_baseline,
    paired_key,
    task_metrics,
)
from lmms_eval.caching.response_cache import ResponseCache  # noqa: E402
from lmms_eval.evaluator_utils import (  # noqa: E402
    consolidate_group_results,
    consolidate_results,
    get_sample_size,
    get_subtask_list,
    get_task_list,
    prepare_print_tasks,
    print_writeout,
)
from lmms_eval.llm_judge.launcher import get_launcher  # noqa: E402
from lmms_eval.loggers.evaluation_tracker import EvaluationTracker  # noqa: E402
from lmms_eval.models.model_utils.efficiency_metrics import build_efficiency_summary  # noqa: E402
from lmms_eval.models.model_utils.usage_metrics import (  # noqa: E402
    is_budget_exceeded,
    reset_usage_metrics,
    set_budget,
    set_task_context,
    summarize_usage_metrics,
)
from lmms_eval.performance import BaselinePerformanceRecorder  # noqa: E402
from lmms_eval.tasks import TaskManager, get_task_dict  # noqa: E402
from lmms_eval.utils import (  # noqa: E402
    create_iterator,
    get_datetime_str,
    get_git_branch_name,
    get_git_commit_hash,
    get_lmms_eval_version_string,
    handle_non_serializable,
    hash_string,
    is_multimodal_content,
    positional_deprecated,
    run_task_tests,
    simple_parse_args_string,
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")
_SENSITIVE_CONFIG_KEYS = {
    "api_key",
    "client_secret",
    "hf_token",
    "huggingface_hub_token",
    "huggingfacehub_api_token",
    "token",
}
# Suffixes also catch prefixed variants: openai_api_key, github_token, my_secret, db_password.
_SENSITIVE_KEY_SUFFIXES = ("api_key", "_token", "_secret", "password")
_SECRET_ASSIGNMENT_RE = re.compile(r"(?i)(^|[,\s])(\w*(?:api_key|token|secret|password))=([^,\s]+)")
_HF_TOKEN_VALUE_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")


def _is_sensitive_config_key(key) -> bool:
    key_lower = str(key).lower()
    return key_lower in _SENSITIVE_CONFIG_KEYS or key_lower.endswith(_SENSITIVE_KEY_SUFFIXES)


def _redact_eval_config_secrets(value):
    if isinstance(value, dict):
        return {key: ("[REDACTED]" if _is_sensitive_config_key(key) else _redact_eval_config_secrets(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_redact_eval_config_secrets(item) for item in value)
    if isinstance(value, str):
        value = _SECRET_ASSIGNMENT_RE.sub(r"\1\2=[REDACTED]", value)
        return _HF_TOKEN_VALUE_RE.sub("[REDACTED]", value)
    return value


def _performance_phase(recorder: Optional[BaselinePerformanceRecorder], name: str):
    return recorder.phase(name) if recorder is not None else nullcontext()


def _request_count_summary(requests: list[Instance]) -> tuple[int, int, int]:
    real_requests = [request for request in requests if not (request.metadata or {}).get("__padding_only__", False)]
    return len(real_requests), len({request.doc_id for request in real_requests}), len(requests) - len(real_requests)


class FailedRequestsError(RuntimeError):
    """Some requests got no model response, so the run stopped before scoring."""


def _raise_on_failed_requests(eval_tasks) -> None:
    """Stop before scoring if a backend returned its failure text for any request.

    Task parsers read that text like a real reply, so an outage would change the
    score instead of raising an error. Tasks that score the text on purpose set
    ``score_failed_requests: true``. Counts are shared across ranks so every
    rank stops at the same point.
    """
    failed: collections.Counter = collections.Counter()
    sent: collections.Counter = collections.Counter()
    first_error = None
    for task_output in eval_tasks:
        if getattr(task_output.task.config, "score_failed_requests", False):
            continue
        for instance in task_output.task.instances:
            if instance.request_type == "loglikelihood" or (instance.metadata or {}).get("__padding_only__", False):
                continue
            sent[task_output.task_name] += 1
            error = next((response for response in instance.resps if is_failed_request(response)), None)
            if error is not None:
                failed[task_output.task_name] += 1
                first_error = first_error or error
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (failed, sent, first_error))
        failed, sent, first_error = collections.Counter(), collections.Counter(), None
        for rank_failed, rank_sent, rank_error in gathered:
            failed.update(rank_failed)
            sent.update(rank_sent)
            first_error = first_error or rank_error
    if failed:
        counts = ", ".join(f"{name} {failed[name]}/{sent[name]}" for name in failed)
        raise FailedRequestsError(
            f"Requests got no model response after all retries ({counts}), so the run stops before scoring: their failure text would be scored as if it were the model's answer. Rerun once the backend works. First error: {first_error}"
        )


def _clone_padding_request(pad_source: Instance) -> Instance:
    pad_instance = copy.copy(pad_source)
    pad_instance.metadata = dict(pad_source.metadata or {})
    pad_instance.metadata["__padding_only__"] = True
    pad_instance.resps = []
    pad_instance.token_counts = []
    return pad_instance


def _enable_reentrant_filelocks() -> None:
    """Force singleton file locks so nested load_dataset calls cannot deadlock.

    filelock >= 3.16 detects in-thread deadlocks via a global ``_registry``
    that tracks *all* held locks by canonical path and instance ``id()``.
    Meanwhile, ``is_singleton=True`` caches instances per-class in
    ``cls._instances``.  ``filelock.FileLock`` (``UnixFileLock``) and
    ``datasets.utils._filelock.FileLock`` are **different classes**, so each
    maintains a separate singleton cache — two distinct instances can end up
    targeting the same OS lock file, triggering the global deadlock check.

    Fix: maintain a **cross-class** singleton cache keyed on the canonical
    lock path.  Any target-class ``FileLock(path)`` call returns the single
    cached instance regardless of which class originated it.
    """
    if getattr(_enable_reentrant_filelocks, "_patched", False):
        return

    import filelock as _fl
    from datasets.utils import _filelock as _datasets_filelock

    # Reach the lock metaclass through the public base class: filelock keeps it in a private
    # module that moved in 4.3 (``filelock._api`` no longer exists there).
    lock_meta = type(_fl.BaseFileLock)
    if "__call__" not in vars(lock_meta):
        # filelock < 3.15.3 has no singleton metaclass to patch (FileLockMeta first shipped in 3.15.2, yanked).
        _enable_reentrant_filelocks._patched = True
        return

    target_lock_classes = tuple(
        cls
        for cls in (
            getattr(_fl, "FileLock", None),
            getattr(_datasets_filelock, "FileLock", None),
        )
        if cls is not None
    )

    original_call = lock_meta.__call__
    _cross_class_cache: dict[str, _fl.BaseFileLock] = {}

    def _patched_call(cls, lock_file, *args, **kwargs):
        if cls in target_lock_classes:
            canonical = str(lock_file)
            cached = _cross_class_cache.get(canonical)
            if cached is not None:
                return cached
            kwargs.setdefault("is_singleton", True)
            # datasets fills in ``mode`` from the umask inside ``__init__``; do the same here so the
            # singleton check, which runs before ``__init__``, sees the arguments the instance was built with.
            if cls is getattr(_datasets_filelock, "FileLock", None) and "mode" not in kwargs:
                umask = os.umask(0o666)
                os.umask(umask)
                kwargs["mode"] = 0o666 & ~umask
            instance = original_call(cls, lock_file, *args, **kwargs)
            _cross_class_cache[canonical] = instance
            return instance
        return original_call(cls, lock_file, *args, **kwargs)

    lock_meta.__call__ = _patched_call
    _enable_reentrant_filelocks._patched = True


def _looks_like_image_ref(value: str) -> bool:
    lowered = value.lower().strip()
    if lowered.startswith("data:image/"):
        return True
    if lowered.startswith(("http://", "https://", "file://")):
        return any(ext in lowered for ext in IMAGE_EXTENSIONS)
    return lowered.endswith(IMAGE_EXTENSIONS)


def _guess_image_mime(path_hint: Optional[str]) -> str:
    if path_hint:
        guessed, _ = mimetypes.guess_type(path_hint)
        if guessed and guessed.startswith("image/"):
            return guessed
    return "image/png"


def _append_image_source(target: list[str], source: str, seen: set[str], max_items: int) -> None:
    if not source or source in seen or len(target) >= max_items:
        return
    seen.add(source)
    target.append(source)


def _extract_image_sources(value, out: list[str], seen: set[str], max_items: int = 4, max_inline_bytes: int = 300_000) -> None:
    if len(out) >= max_items:
        return

    if isinstance(value, str):
        if _looks_like_image_ref(value):
            _append_image_source(out, value, seen, max_items)
        return

    if isinstance(value, dict):
        path_hint: Optional[str] = None
        for key in ("url", "uri", "path", "image", "image_url", "image_path"):
            candidate = value.get(key)
            if isinstance(candidate, str):
                if key == "path":
                    path_hint = candidate
                if _looks_like_image_ref(candidate):
                    _append_image_source(out, candidate, seen, max_items)

        raw_bytes = value.get("bytes")
        if isinstance(raw_bytes, (bytes, bytearray)) and 0 < len(raw_bytes) <= max_inline_bytes and len(out) < max_items:
            mime = _guess_image_mime(path_hint)
            encoded = base64.b64encode(raw_bytes).decode("ascii")
            _append_image_source(out, f"data:{mime};base64,{encoded}", seen, max_items)

        for nested in value.values():
            _extract_image_sources(nested, out, seen, max_items=max_items, max_inline_bytes=max_inline_bytes)
        return

    if isinstance(value, (list, tuple)):
        for item in value:
            _extract_image_sources(item, out, seen, max_items=max_items, max_inline_bytes=max_inline_bytes)
            if len(out) >= max_items:
                break


def _collect_input_media(doc: dict, request_args: list) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    _extract_image_sources(doc, sources, seen)
    for arg in request_args:
        if len(sources) >= 4:
            break
        _extract_image_sources(arg, sources, seen)
    return sources


@dataclass
class _ProcessedDocument:
    metrics: dict
    per_sample_scores: dict
    logged_sample: Optional[dict]


def _thread_map_ordered(function: Callable, items, max_workers: int, on_complete: Optional[Callable] = None) -> list:
    """Run ``function`` concurrently while returning results in input order.

    Only ``2 * max_workers`` inputs are materialized at once. This keeps media
    documents bounded in memory while allowing a slow early document to finish
    after later documents without stalling the worker pool.
    """

    if max_workers < 1:
        raise ValueError(f"process_docs_parallel must be at least 1, got {max_workers}")

    if max_workers == 1:
        results = []
        for item in items:
            results.append(function(item))
            if on_complete is not None:
                on_complete()
        return results

    indexed_items = iter(enumerate(items))
    completed = []
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="lmms-process-results") as executor:
        pending = {}

        def submit_next() -> bool:
            try:
                index, item = next(indexed_items)
            except StopIteration:
                return False
            pending[executor.submit(function, item)] = index
            return True

        for _ in range(max_workers * 2):
            if not submit_next():
                break

        while pending:
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                completed.append((index, future.result()))
                if on_complete is not None:
                    on_complete()
                submit_next()

    completed.sort(key=lambda item: item[0])
    return [result for _, result in completed]


_REPEAT_MISMATCH_WARNED: set = set()


def _per_repeat_filtered_results(requests: list, *, doc, task: Task, filter_key: str, repeats: int, reasoning_tags, split_responses: bool = False) -> list[list]:
    """Return one ``process_results`` input per repeated generation of a document.

    With ``repeats=K`` the task builds one ``Instance`` per request and the
    evaluator sends it to the model ``K`` times, so each request carries ``K``
    raw responses in ``req.resps``. The task's filter ensemble then reduces
    them to a single value (``take_first`` by default), which only describes
    the first repeat. To score every repeat, run the ensemble named
    ``filter_key`` on each raw response on its own.

    A layout with one request per repeat, each holding a single response,
    is scored from ``filtered_resps`` directly.

    Splitting the responses of one request is only valid when ``repeats`` came
    from the CLI ``--repeats`` (``split_responses=True``). Tasks that set
    ``repeats`` in their YAML (pass@k, maj@k, ``take_first_k``) score all
    responses together, so they are left to the default scoring.
    """
    if len(requests) == repeats and all(len(req.resps) <= 1 for req in requests):
        return [[req.filtered_resps[filter_key]] for req in requests]

    if not split_responses or not requests:
        return []

    if any(len(req.resps) != repeats for req in requests):
        task_name = getattr(getattr(task, "config", None), "task", None)
        if task_name not in _REPEAT_MISMATCH_WARNED:
            _REPEAT_MISMATCH_WARNED.add(task_name)
            eval_logger.warning(f"[Model Stability] {task_name}: expected {repeats} responses per request but got {sorted({len(req.resps) for req in requests})}; skipping the per-repeat stability metrics for these documents.")
        return []

    ensemble = next((f for f in getattr(task, "_filters", []) if f.name == filter_key), None)
    if ensemble is None:
        return []

    def filter_one(response):
        filtered = [[response]]
        for current_filter in ensemble.filters:
            filtered = current_filter.apply(filtered, [doc])
        filtered = list(filtered)[0]
        if reasoning_tags is not None:
            if isinstance(filtered, str):
                filtered = strip_reasoning_tags(filtered, reasoning_tags)
            elif isinstance(filtered, list):
                filtered = [strip_reasoning_tags(value, reasoning_tags) if isinstance(value, str) else value for value in filtered]
        return filtered

    return [[filter_one(req.resps[repeat_index]) for req in requests] for repeat_index in range(repeats)]


def _process_document_results(item, *, task: Task, filter_key: str, reasoning_tags, log_samples: bool, prefetched=None) -> _ProcessedDocument:
    """Run one document's scoring without mutating shared ``TaskOutput`` state."""

    doc_id, doc, requests = item

    if reasoning_tags is not None:
        for req in requests:
            raw_resp = req.filtered_resps[filter_key]
            req.raw_filtered_resps[filter_key] = raw_resp
            if isinstance(raw_resp, str):
                req.filtered_resps[filter_key] = strip_reasoning_tags(raw_resp, reasoning_tags)
            elif isinstance(raw_resp, list):
                req.filtered_resps[filter_key] = [strip_reasoning_tags(response, reasoning_tags) if isinstance(response, str) else response for response in raw_resp]

    predictions = [req.filtered_resps[filter_key] for req in requests]
    if prefetched is None:
        metrics = task.process_results(doc, predictions)
    else:
        # Consume the worker result exactly once, preserving error and sample ordering.
        judged, metrics = prefetched.result()
        if filter_key != "none" or judged != predictions:
            raise RuntimeError(f"Prefetched judge input differs from final scoring input for document {doc_id}")

    per_sample_scores = {}
    repeats = task.config.repeats if hasattr(task, "config") and hasattr(task.config, "repeats") else 1
    if repeats > 1:
        split_responses = getattr(task, "_cli_repeats", False) is True
        for repeat_results in _per_repeat_filtered_results(requests, doc=doc, task=task, filter_key=filter_key, repeats=repeats, reasoning_tags=reasoning_tags, split_responses=split_responses):
            sample_metrics = task.process_results(doc, repeat_results)
            for metric_name, value in sample_metrics.items():
                per_sample_scores.setdefault(metric_name, []).append(value)

    logged_sample = None
    if log_samples:
        target = task.doc_to_target(doc)
        saved_doc = {key: value for key, value in doc.items() if not is_multimodal_content(value)}
        filtered_arguments = []
        for req in requests:
            for value in req.args:
                if isinstance(value, (str, int, float, bool, list, dict, type(None))):
                    filtered_arguments.append(value)

        input_media = _collect_input_media(doc, filtered_arguments)
        per_sample_token_counts = []
        for req in requests:
            if req.token_counts:
                token_counts = req.token_counts[0]
                per_sample_token_counts.append(token_counts.to_dict() if token_counts is not None else None)
            else:
                per_sample_token_counts.append(None)

        logged_sample = {
            "doc_id": doc_id,
            "filter": filter_key,
            "doc": saved_doc,
            "target": target,
            "arguments": filtered_arguments,
            # The raw generations, not the filter output: an answer-extraction filter (regex, MCQ) would otherwise replace them.
            "resps": [req.resps for req in requests],
            "filtered_resps": [req.filtered_resps[filter_key] for req in requests],
            "token_counts": per_sample_token_counts,
            "doc_hash": hash_string(
                json.dumps(
                    requests[0].doc,
                    indent=2,
                    default=handle_non_serializable,
                    ensure_ascii=False,
                )
            ),
        }
        if input_media:
            logged_sample["input_media"] = input_media
        logged_sample.update(metrics)

    return _ProcessedDocument(metrics=metrics, per_sample_scores=per_sample_scores, logged_sample=logged_sample)


def reject_apply_chat_template(apply_chat_template: bool) -> None:
    """Raise before any model loads when ``apply_chat_template`` is requested.

    The option comes from lm-evaluation-harness, but no lmms-eval model provides the ``apply_chat_template`` /
    ``chat_template`` attributes it reads, and the few-shot sampler lacks the chat-context methods it calls, so a
    run that sets it can only crash after the model has loaded. lmms-eval models format their own prompts instead.
    """
    if apply_chat_template:
        raise ValueError(
            "apply_chat_template (and fewshot_as_multiturn, which needs it) is not supported: lmms-eval models format "
            "their own prompts, chat models from the task's doc_to_messages and simple models with their own "
            "conversation templates. Run without --apply_chat_template and --fewshot_as_multiturn."
        )


@positional_deprecated
def simple_evaluate(
    model,
    model_args: Optional[Union[str, dict]] = None,
    launcher_args: Optional[Union[str, dict]] = None,
    tasks: Optional[List[Union[str, dict, object]]] = None,
    num_fewshot: Optional[int] = None,
    batch_size: Optional[Union[int, str]] = None,
    max_batch_size: Optional[int] = None,
    device: Optional[str] = None,
    use_cache: Optional[str] = None,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    delete_requests_cache: bool = False,
    limit: Optional[Union[int, float]] = None,
    offset: int = 0,
    bootstrap_iters: int = 100000,
    check_integrity: bool = False,
    write_out: bool = False,
    log_samples: bool = True,
    evaluation_tracker: Optional[EvaluationTracker] = None,
    system_instruction: Optional[str] = None,
    apply_chat_template: bool = False,
    fewshot_as_multiturn: bool = False,
    gen_kwargs: Optional[str] = None,
    task_manager: Optional[TaskManager] = None,
    verbosity: str = "INFO",
    predict_only: bool = False,
    random_seed: int = 0,
    numpy_random_seed: int = 1234,
    torch_random_seed: int = 1234,
    fewshot_random_seed: int = 1234,
    datetime_str: str = get_datetime_str(),
    distributed_executor_backend: str = "accelerate",
    cli_args=None,
    force_simple: bool = False,
    repeats: int = 1,
    baseline: Optional[str] = None,
    max_tokens: Optional[int] = None,
    process_docs_parallel: int = 4,
    performance_recorder: Optional[BaselinePerformanceRecorder] = None,
    judge_prefetch: bool = False,
):
    """Instantiate and evaluate a model on a list of tasks.

    :param model: Union[str, LM]
        Name of model or LM object, see lmms_eval.models.get_model
    :param model_args: Optional[str, dict]
        String or dict arguments for each model class, see LM.create_from_arg_string and LM.create_from_arg_object.
        Ignored if `model` argument is a LM object.
    :param tasks: list[Union[str, dict, Task]]
        List of task names or Task objects. Task objects will be taken to have name task.EVAL_HARNESS_NAME if defined and type(task).__name__ otherwise.
    :param num_fewshot: int
        Number of examples in few-shot context
    :param batch_size: int or str, optional
        Batch size for model
    :param max_batch_size: int, optional
        Maximal batch size to try with automatic batch size detection
    :param device: str, optional
        PyTorch device (e.g. "cpu" or "cuda:0") for running models
    :param use_cache: str, optional
        Path to a response-cache root directory or SQLite .db file for response-level caching. `None` to disable.
    :param cache_requests: bool, optional
        Speed up evaluation by caching the building of dataset requests. `None` if not caching.
    :param rewrite_requests_cache: bool, optional
        Rewrites all of the request cache if set to `True`. `None` if not desired.
    :param delete_requests_cache: bool, optional
        Deletes all of the request cache if set to `True`. `None` if not desired.
    :param limit: int or float, optional
        Limit the number of examples per task (only use this for testing), If <1, limit is a percentage of the total number of examples.
    :param offset: int, optional
        Start evaluation from this dataset index for each task.
    :param bootstrap_iters:
        Number of iterations for bootstrap statistics, used when calculating stderrs. set to 0 for no stderr calculations to be performed.
    :param check_integrity: bool
        Whether to run the relevant part of the test suite for the tasks
    :param write_out: bool
        If True, write out an example document and model input for checking task integrity
    :param log_samples: bool
        If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis
    :param repeats: int
        Number of repeated generations per question for k-samples stability metrics.
    :param system_instruction: str
        System instruction to be applied to the prompt
    :param apply_chat_template: bool
        If True, apply chat template to the prompt
    :param fewshot_as_multiturn: bool
        Whether to provide the fewshot examples as a multiturn conversation or a single user turn.
    :param gen_kwargs: str
        String arguments for model generation
        Ignored for all tasks with loglikelihood output_type
    :param predict_only: bool
        If true only model outputs will be generated and returned. Metrics will not be evaluated
    :param random_seed: int
        Random seed for python's random module. If set to None, the seed will not be set.
    :param numpy_random_seed: int
        Random seed for numpy. If set to None, the seed will not be set.
    :param torch_random_seed: int
        Random seed for torch. If set to None, the seed will not be set.
    :param fewshot_random_seed: int
        Random seed for fewshot sampler random generator. If set to None, the seed of generator will be set to None.
    :param distributed_executor_backend: str
        The backend to use for distributed execution, `accelerate` or `torchrun`. Defaults to "accelerate" for the `accelerate` library.
    :param process_docs_parallel: int
        Number of worker threads used for per-document ``process_results`` calls. Set to 1 for serial postprocessing.
    :param judge_prefetch: bool
        Allow eligible remote judges to start during generation. Disabled by default and for prediction-only runs.
    :return
        Dictionary of results
    """
    seed_message = []
    if random_seed is not None:
        # See https://github.com/EleutherAI/lm-evaluation-harness/pull/1412
        seed_message.append(f"Setting random seed to {random_seed}")
        random.seed(random_seed)

    if numpy_random_seed is not None:
        seed_message.append(f"Setting numpy seed to {numpy_random_seed}")
        np.random.seed(numpy_random_seed)

    if torch_random_seed is not None:
        seed_message.append(f"Setting torch manual seed to {torch_random_seed}")
        torch.manual_seed(torch_random_seed)

    if seed_message:
        eval_logger.info(" | ".join(seed_message))

    assert tasks != [], "No tasks specified, or no tasks found. Please verify the task names."

    reject_apply_chat_template(apply_chat_template)

    process_docs_parallel = int(process_docs_parallel)
    if process_docs_parallel < 1:
        raise ValueError(f"process_docs_parallel must be at least 1, got {process_docs_parallel}")

    assert distributed_executor_backend in {"accelerate", "torchrun"}, f"Invalid distributed executor backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'."

    if gen_kwargs:
        gen_kwargs = simple_parse_args_string(gen_kwargs)
        eval_logger.warning("generation_kwargs specified through cli, these settings will be used over set parameters in yaml tasks.")
        if gen_kwargs == "":
            gen_kwargs = None

    if model_args is None:
        model_args = ""

    if launcher_args is not None:
        launcher_args = simple_parse_args_string(launcher_args)
        launcher_name = launcher_args.pop("name")
        eval_launcher = get_launcher(launcher_name)(**launcher_args)
    else:
        eval_launcher = None

    with _performance_phase(performance_recorder, "task_resolution"):
        if task_manager is None:
            task_manager = TaskManager(verbosity, model_name=model)

    with _performance_phase(performance_recorder, "model_load"):
        if isinstance(model, str):
            if model_args is None:
                model_args = ""
            lm = models.get_model(model, force_simple).create_from_arg_string(
                model_args,
                {
                    "batch_size": batch_size,
                    "max_batch_size": max_batch_size,
                    "device": device,
                },
            )
        elif isinstance(model, lmms_eval.api.model.lmms):
            lm = model
    task_type = "simple" if lm.is_simple else "chat"

    # filelock >= 3.16 decides singleton behavior in the metaclass __call__ path,
    # before __init__ runs. datasets.load_dataset() uses datasets.utils._filelock.FileLock,
    # which wraps filelock separately, so patch the shared metaclass instead.
    _enable_reentrant_filelocks()

    # Make SSLContext picklable so dill/datasets can fingerprint closures that
    # capture the HF Hub HTTP session.  Without this, datasets 4.x raises
    # "TypeError: cannot pickle 'SSLContext' object" during load_dataset().
    import ssl

    if not hasattr(ssl.SSLContext, "_orig_reduce"):
        ssl.SSLContext._orig_reduce = True  # sentinel to avoid double-patching
        ssl.SSLContext.__reduce__ = lambda self: (ssl.SSLContext, (self.protocol,))

    # Stagger dataset loading across ranks to avoid cross-process FileLock contention
    # on shared FS.  Rank 0 loads first (populates HF cache), then all others load
    # from warm cache after a barrier.
    # NOTE: use torch.distributed directly (not `dist`) because later code in this function
    # has local `import torch.distributed as dist` which shadows the module-level import.
    if torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        if rank == 0:
            eval_logger.info("Rank 0: loading datasets first to warm HF cache")
            with _performance_phase(performance_recorder, "task_resolution"):
                task_dict = get_task_dict(tasks, task_manager, task_type)
        torch.distributed.barrier()
        if rank != 0:
            eval_logger.info(f"Rank {rank}: loading datasets from warm cache")
            with _performance_phase(performance_recorder, "task_resolution"):
                task_dict = get_task_dict(tasks, task_manager, task_type)
    else:
        with _performance_phase(performance_recorder, "task_resolution"):
            task_dict = get_task_dict(tasks, task_manager, task_type)

    # helper function to recursively apply config overrides to leaf subtasks, skipping their constituent groups.
    # (setting of num_fewshot ; bypassing metric calculation ; setting fewshot seed)
    def _adjust_config(task_dict):
        adjusted_task_dict = {}
        for task_name, task_obj in task_dict.items():
            if isinstance(task_obj, dict):
                adjusted_task_dict = {
                    **adjusted_task_dict,
                    **{task_name: _adjust_config(task_obj)},
                }

            else:
                task_obj = task_dict[task_name]
                if type(task_obj) is tuple:
                    group, task_obj = task_obj
                    if task_obj is None:
                        continue
                lm.task_dict[task_name] = task_obj.dataset
                if "generate_until" in task_obj.get_config("output_type"):
                    if gen_kwargs is not None:
                        task_obj.set_config(key="generation_kwargs", value=gen_kwargs, update=True)

                if predict_only:
                    eval_logger.info(f"Processing {task_name} in output-only mode. Metrics will not be calculated!")
                    # we have to change the class properties post-hoc. This is pretty hacky.
                    task_obj.override_metric(metric_name="bypass")

                # override tasks' fewshot values to the provided num_fewshot arg value
                # except if tasks have it set to 0 manually in their configs--then we should never overwrite that
                if num_fewshot is not None:
                    if (default_num_fewshot := task_obj.get_config("num_fewshot")) == 0:
                        eval_logger.info(f"num_fewshot has been set to 0 for {task_name} in its config. Manual configuration will be ignored.")
                    else:
                        eval_logger.warning(f"Overwriting default num_fewshot of {task_name} from {default_num_fewshot} to {num_fewshot}")
                        task_obj.set_config(key="num_fewshot", value=num_fewshot)
                else:
                    # if num_fewshot not provided, and the task does not define a default one, default to 0
                    if (default_num_fewshot := task_obj.get_config("num_fewshot")) is None:
                        task_obj.set_config(key="num_fewshot", value=0)
                # fewshot_random_seed set for tasks, even with a default num_fewshot (e.g. in the YAML file)
                task_obj.set_fewshot_seed(seed=fewshot_random_seed)
                # eval_logger.info(f"Setting fewshot random generator seed to {fewshot_random_seed}")

                # Handle repeated generations for model stability measurement (k-samples mode)
                if repeats > 1:
                    default_repeats = task_obj.get_config("repeats") or 1
                    eval_logger.info(f"[Model Stability] Setting repeats={repeats} for {task_name} (was: {default_repeats})")
                    task_obj.set_config(key="repeats", value=repeats)
                    # Only a CLI repeat count scores every repeat on its own; YAML ``repeats`` tasks (pass@k, maj@k) keep scoring all responses together.
                    task_obj._cli_repeats = default_repeats <= 1

                adjusted_task_dict[task_name] = task_obj

        return adjusted_task_dict

    task_dict = _adjust_config(task_dict)

    if check_integrity:
        run_task_tests(task_list=tasks)

    if evaluation_tracker is not None:
        evaluation_tracker.general_config_tracker.log_experiment_args(
            model_source=model,
            model_args=model_args,
            system_instruction=system_instruction,
            chat_template=lm.chat_template if apply_chat_template else None,
            fewshot_as_multiturn=fewshot_as_multiturn,
        )

    from lmms_eval.models.model_utils.gen_metrics import reset_logged_metrics

    reset_logged_metrics()
    reset_usage_metrics()
    if max_tokens is not None:
        set_budget(max_tokens=max_tokens)

    # Getting the rank settings
    _local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    response_cache = None
    if use_cache is not None:
        response_cache = ResponseCache.create(
            cache_root=use_cache,
            model=model,
            model_args=model_args,
            task_dict=task_dict,
            model_object=lm,
            world_size=world_size,
            global_rank=global_rank,
        )

    eval_succeeded = False
    try:
        results = evaluate(
            lm=lm,
            task_dict=task_dict,
            limit=limit,
            offset=offset,
            cache_requests=cache_requests,
            rewrite_requests_cache=rewrite_requests_cache,
            bootstrap_iters=bootstrap_iters,
            write_out=write_out,
            log_samples=True if predict_only else log_samples,
            system_instruction=system_instruction,
            apply_chat_template=apply_chat_template,
            fewshot_as_multiturn=fewshot_as_multiturn,
            verbosity=verbosity,
            distributed_executor_backend=distributed_executor_backend,
            cli_args=cli_args,
            eval_server_launcher=eval_launcher,
            response_cache=response_cache,
            process_docs_parallel=process_docs_parallel,
            performance_recorder=performance_recorder,
            judge_prefetch=False if predict_only else judge_prefetch,
        )
        eval_succeeded = True
    finally:
        if response_cache is not None:
            response_cache.finalize(
                success=eval_succeeded,
                dist_backend=distributed_executor_backend,
                accelerator=getattr(lm, "accelerator", None),
            )
    if global_rank == 0:
        from lmms_eval.models.model_utils.gen_metrics import summarize_logged_metrics

        if isinstance(model, str):
            model_name = model
        elif hasattr(model, "config") and hasattr(model.config, "_name_or_path"):
            model_name = model.config._name_or_path
        else:
            model_name = type(model).__name__

        # add info about the model and few shot config
        results["config"] = {
            "model": model_name,
            "model_args": model_args,
        }
        # add more detailed model info if available TODO: add model info
        # if isinstance(lm, lmms_eval.models.huggingface.HFLM):
        #     results["config"].update(lm.get_model_info())
        # add info about execution
        results["config"].update(
            {
                "model_backend": f"{type(lm).__module__}.{type(lm).__name__} ({task_type})",
                "batch_size": batch_size,
                "batch_sizes": (list(lm.batch_sizes.values()) if hasattr(lm, "batch_sizes") else []),
                "device": device,
                "use_cache": use_cache,
                "limit": limit,
                "offset": offset,
                "bootstrap_iters": bootstrap_iters,
                "process_docs_parallel": process_docs_parallel,
                "gen_kwargs": gen_kwargs,
                "random_seed": random_seed,
                "numpy_seed": numpy_random_seed,
                "torch_seed": torch_random_seed,
                "fewshot_seed": fewshot_random_seed,
            }
        )
        if judge_prefetch is True and not predict_only:
            results["config"]["judge_prefetch"] = True
        # Store full resolved CLI args for reproducibility
        if cli_args is not None:
            resolved = {}
            for key, value in vars(cli_args).items():
                try:
                    json.dumps(value)
                    resolved[key] = value
                except (TypeError, ValueError):
                    resolved[key] = str(value)
            results["config"]["resolved_cli_args"] = resolved

        results["config"] = _redact_eval_config_secrets(results["config"])

        results["git_hash"] = get_git_commit_hash()
        results["git_branch"] = get_git_branch_name()
        results["lmms_eval_version"] = get_lmms_eval_version_string()
        results["date"] = datetime_str
        throughput_summary = summarize_logged_metrics()
        if throughput_summary:
            results["throughput"] = throughput_summary
        usage_summary = summarize_usage_metrics()
        results["usage"] = usage_summary
        efficiency_summary = build_efficiency_summary(results)
        if efficiency_summary:
            results["efficiency"] = efficiency_summary
        # add_env_info(results)  # additional environment info to results
        # add_tokenizer_info(results, lm)  # additional info about tokenizer

        # Baseline comparison (paired t-test)
        if baseline:
            baseline_display_name = get_baseline_display_name(baseline)

            samples_by_task = results.get("samples", {})
            for task_name in results.get("results", {}).keys():
                # Group rows have no samples of their own, so there is nothing to pair
                if samples_by_task and task_name not in samples_by_task:
                    continue
                try:
                    baseline_samples, baseline_agg = load_baseline(baseline, task_name)
                    current_samples = samples_by_task.get(task_name)
                    if not current_samples:
                        eval_logger.warning(f"[Baseline] Skipping {task_name}: the paired comparison needs per-sample scores, so run with --log_samples")
                        continue
                    task_config = results.get("configs", {}).get(task_name, {})
                    score_key = task_config.get("score_key", "score")
                    task_results = results["results"][task_name]
                    comparison = compare_with_baseline(task_results, current_samples, baseline_samples, score_key)
                    if not comparison:
                        eval_logger.warning(f"[Baseline] Skipping {task_name}: no metric has a per-sample number on both sides for at least 2 samples (score_key='{score_key}')")
                        continue
                    task_results["paired_baseline"] = baseline_display_name
                    task_results.update(comparison)
                    for metric, filter_key in task_metrics(task_results):
                        if paired_key(metric, "p_value", filter_key) in comparison:
                            mean_diff = comparison[paired_key(metric, "mean_diff", filter_key)]
                            p_value = comparison[paired_key(metric, "p_value", filter_key)]
                            n = comparison[paired_key(metric, "n", filter_key)]
                            eval_logger.info(f"[Baseline] {task_name} {metric},{filter_key}: diff={mean_diff:+.4f}, p={p_value:.4f}, n={n}")
                except Exception as e:
                    eval_logger.warning(f"[Baseline] Failed for {task_name}: {e}")

        return results
    else:
        return None


decontaminate_suffix = "_decontaminate"


def _run_generate_until_agentic(
    lm,
    requests: list[Instance],
    agentic_trace_mode: str = "basic",
    response_cache: Optional[ResponseCache] = None,
) -> list[str]:
    responses: list[str] = []

    for req in requests:
        if len(req.args) == 6:
            responses.append(_run_messages_agentic(lm, req, agentic_trace_mode=agentic_trace_mode, response_cache=response_cache))
            continue
        (
            current_context,
            generation_kwargs,
            current_doc_to_visual,
            doc_to_text,
            doc_id,
            task_name,
            split,
        ) = req.args

        if not callable(doc_to_text):
            raise ValueError("generate_until_agentic requires callable doc_to_text")

        max_agentic_steps = int(generation_kwargs.get("max_agentic_steps", 12))
        base_generation_kwargs = copy.deepcopy(generation_kwargs)
        base_generation_kwargs.pop("max_agentic_steps", None)

        model_outputs: list[str] = []
        previous_round_info = None
        final_response = ""
        full_round_trace: list[dict] = []

        for round_idx in range(max_agentic_steps):
            round_input_context = current_context
            if getattr(lm, "is_simple", False):
                single_req = Instance(
                    request_type="generate_until",
                    arguments=(current_context, copy.deepcopy(base_generation_kwargs), current_doc_to_visual, doc_id, task_name, split),
                    idx=0,
                    metadata=req.metadata,
                )
            else:
                _current_doc = lm.task_dict[task_name][split][doc_id]

                def _agentic_doc_to_messages(_doc):
                    visuals = current_doc_to_visual(_doc)
                    if visuals is None:
                        visuals = []
                    content = []
                    for visual in visuals:
                        if isinstance(visual, dict):
                            content.append({"type": "audio", "url": visual})
                        elif isinstance(visual, str):
                            content.append({"type": "video", "url": visual})
                        else:
                            content.append({"type": "image", "url": visual})
                    content.append({"type": "text", "text": current_context})
                    return [{"role": "user", "content": content}]

                single_req = Instance(
                    request_type="generate_until",
                    arguments=(current_context, _agentic_doc_to_messages, copy.deepcopy(base_generation_kwargs), doc_id, task_name, split),
                    idx=0,
                    metadata=req.metadata,
                )
            if response_cache is not None:
                current_raw_output = response_cache.execute(lm, "generate_until", [single_req])[0]
            else:
                current_raw_output = lm.generate_until([single_req])[0]
            current_output, _ = unwrap_generation_output(current_raw_output)
            model_outputs.append(current_output)
            final_response = current_output

            step_payload = doc_to_text(
                lm.task_dict[task_name][split][doc_id],
                previous_output=model_outputs,
                round_idx=round_idx + 1,
                previous_round_info=previous_round_info,
            )

            if isinstance(step_payload, tuple) and len(step_payload) == 5:
                visuals, next_context, terminal_signal, updated_outputs, next_round_info = step_payload
                if updated_outputs is not None:
                    model_outputs = list(updated_outputs)
                    if model_outputs:
                        final_response = model_outputs[-1]
                previous_round_info = next_round_info

                if agentic_trace_mode == "full":
                    round_record = {
                        "round_idx": round_idx + 1,
                        "round_input": round_input_context,
                        "model_output": current_output,
                        "terminal": bool(terminal_signal),
                    }
                    if isinstance(next_round_info, dict):
                        round_record["state"] = next_round_info.get("state")
                        round_record["tool_result"] = next_round_info.get("last_tool_result")
                        round_record["tool_calls"] = next_round_info.get("tool_calls")
                        round_record["valid_tool_calls"] = next_round_info.get("valid_tool_calls")
                        round_record["invalid_steps"] = next_round_info.get("invalid_steps")
                    if next_context is not None:
                        round_record["next_input"] = next_context
                    full_round_trace.append(round_record)

                if terminal_signal:
                    break

                if next_context is not None:
                    current_context = next_context
                if visuals is not None:

                    def current_doc_to_visual(_doc, _visuals=visuals):
                        return _visuals
            elif isinstance(step_payload, str):
                current_context = step_payload
            else:
                break

        if previous_round_info is not None and not (isinstance(final_response, str) and final_response.strip().startswith("{")):
            state = previous_round_info.get("state", {}) if isinstance(previous_round_info, dict) else {}
            valid_tool_calls = float(previous_round_info.get("valid_tool_calls", previous_round_info.get("tool_calls", 0))) if isinstance(previous_round_info, dict) else 0.0
            invalid_steps = float(previous_round_info.get("invalid_steps", 0.0)) if isinstance(previous_round_info, dict) else 0.0
            fallback_payload = {
                "success": False,
                "error": "max_agentic_steps_reached",
                "tool_calls": float(previous_round_info.get("tool_calls", 0)) if isinstance(previous_round_info, dict) else 0.0,
                "valid_tool_calls": valid_tool_calls,
                "invalid_steps": invalid_steps,
                "state": state,
                "last_model_output": final_response,
                "trace": model_outputs,
            }
            if isinstance(state, dict):
                for key in ["cash", "days_elapsed", "inventory", "mobile_data_working"]:
                    if key in state:
                        fallback_payload[key] = state[key]
            final_response = json.dumps(fallback_payload, ensure_ascii=False)

        if agentic_trace_mode == "full":
            try:
                parsed_response = json.loads(final_response) if isinstance(final_response, str) else None
                if isinstance(parsed_response, dict):
                    parsed_response["agentic_trace_mode"] = "full"
                    parsed_response["agentic_rounds"] = full_round_trace
                    final_response = json.dumps(parsed_response, ensure_ascii=False)
            except (TypeError, json.JSONDecodeError):
                pass

        responses.append(final_response)

    return responses


def _run_messages_agentic(lm, req: Instance, *, agentic_trace_mode: str, response_cache=None) -> str:
    """Run a task-owned message conversation, closing any live environment.

    A round callback returns ``(messages, terminal, outputs, info)``. ``info``
    may hold a live environment, but only its JSON-safe ``state`` summary is
    included in traces. Optional ``close`` and ``finalize`` callbacks release
    resources and provide metrics when the step budget is exhausted.
    """
    if getattr(lm, "is_simple", False):
        raise ValueError("agentic doc_to_messages requires a chat model backend")
    context, doc_to_messages, generation_kwargs, doc_id, task_name, split = req.args
    doc = lm.task_dict[task_name][split][doc_id]
    generation_kwargs = copy.deepcopy(generation_kwargs)
    max_steps = int(generation_kwargs.pop("max_agentic_steps", 12))
    stateful = bool(req.metadata.get("stateful", False))
    outputs = []
    info = None
    trace = []
    response = ""
    try:
        payload = doc_to_messages(doc, round_idx=0, previous_output=outputs, previous_round_info=info)
        for round_idx in range(max_steps + 1):
            if not (isinstance(payload, tuple) and len(payload) == 4):
                raise ValueError("agentic doc_to_messages must return (messages, terminal, outputs, info)")
            messages, terminal, updated_outputs, info = payload
            if updated_outputs is not None:
                outputs = list(updated_outputs)
                if outputs:
                    response = outputs[-1]
            if terminal:
                break
            if round_idx == max_steps:
                finalize = info.get("finalize") if isinstance(info, dict) else None
                if callable(finalize):
                    response = finalize()
                else:
                    response = json.dumps({"success": False, "error": "max_agentic_steps_reached", "trace": outputs}, ensure_ascii=False)
                break
            if not isinstance(messages, list):
                raise TypeError("agentic doc_to_messages must supply a message list before generation")

            def current_messages(_doc, _messages=messages):
                return _messages

            single_req = Instance(
                request_type="generate_until",
                arguments=(context, current_messages, copy.deepcopy(generation_kwargs), doc_id, task_name, split),
                idx=0,
                metadata=req.metadata,
            )
            if response_cache is not None and not stateful:
                raw = response_cache.execute(lm, "generate_until", [single_req])[0]
            else:
                raw = lm.generate_until([single_req])[0]
            response, _ = unwrap_generation_output(raw)
            outputs.append(response)
            payload = doc_to_messages(doc, round_idx=round_idx + 1, previous_output=outputs, previous_round_info=info)
            if agentic_trace_mode == "full":
                next_info = payload[3] if isinstance(payload, tuple) and len(payload) == 4 else None
                state = next_info.get("state") if isinstance(next_info, dict) else None
                trace.append({"round_idx": round_idx + 1, "model_output": response, "state": state})
    except Exception as exc:
        if not stateful:
            raise
        eval_logger.warning(f"Agentic episode failed ({task_name}, doc {doc_id}): {exc!r}")
        response = json.dumps({"success": False, "error": repr(exc), "metrics": {"env_error": 1.0}, "trace": outputs}, ensure_ascii=False)
    finally:
        close = info.get("close") if isinstance(info, dict) else None
        if callable(close):
            try:
                close()
            except Exception as exc:
                eval_logger.warning(f"Could not close agentic environment ({task_name}, doc {doc_id}): {exc!r}")
    if agentic_trace_mode == "full":
        try:
            payload = json.loads(response)
        except (TypeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            payload.update(agentic_trace_mode="full", agentic_rounds=trace)
            response = json.dumps(payload, ensure_ascii=False)
    return response


@positional_deprecated
def evaluate(
    lm,
    task_dict,
    limit: Optional[int] = None,
    offset: int = 0,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    bootstrap_iters: Optional[int] = 100000,
    write_out: bool = False,
    log_samples: bool = True,
    system_instruction: Optional[str] = None,
    apply_chat_template: bool = False,
    fewshot_as_multiturn: bool = False,
    verbosity: str = "INFO",
    distributed_executor_backend: str = "accelerate",
    eval_server_launcher: Optional[Union[str, Callable]] = None,
    cli_args=None,
    response_cache: Optional[ResponseCache] = None,
    process_docs_parallel: int = 4,
    performance_recorder: Optional[BaselinePerformanceRecorder] = None,
    output_dir: Optional[str] = None,
    model_output_dir: Optional[str] = None,
    sample_files: Optional[dict] = None,
    judge_prefetch: bool = False,
):
    """Instantiate and evaluate a model on a list of tasks.

    :param lm: obj
        Language Model
    :param task_dict: dict[str, Task]
        Dictionary of tasks. Tasks will be taken to have name type(task).config.task .
    :param limit: int, optional
        Limit the number of examples per task (only use this for testing)
    :param offset: int, optional
        Start evaluation from this dataset index for each task.
    :param bootstrap_iters:
        Number of iterations for bootstrap statistics, used when calculating stderr. Set to 0 for skipping all stderr calculations.
    :param write_out: bool
        If True, write out an example document and model input for checking task integrity
    :param log_samples: bool
        If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis
    :param system_instruction: str
        System instruction to be applied to the prompt
    :param apply_chat_template: bool
        If True, apply chat template to the prompt
    :param fewshot_as_multiturn: bool
        Whether to provide the fewshot examples as a multiturn conversation or a single user turn.
    :param distributed_executor_backend: str
        The backend to use for distributed execution, `accelerate` or `torchrun`. Defaults to "accelerate" for the `accelerate` library.
    :param process_docs_parallel: int
        Number of worker threads used for per-document ``process_results`` calls. Set to 1 for serial postprocessing.
    :param judge_prefetch: bool
        Use up to ``process_docs_parallel`` workers to score eligible documents while generating.
    :return
        Dictionary of results
    """

    reject_apply_chat_template(apply_chat_template)

    process_docs_parallel = int(process_docs_parallel)
    if process_docs_parallel < 1:
        raise ValueError(f"process_docs_parallel must be at least 1, got {process_docs_parallel}")

    if not isinstance(judge_prefetch, bool):
        raise ValueError("judge_prefetch must be a boolean")

    # stores the final result for each task, for each metric/filter pair.
    results = collections.defaultdict(dict)
    # Tracks each task's version.
    versions = collections.defaultdict(dict)
    # Tracks the YAML configs of all chosen tasks.
    configs = collections.defaultdict(dict)
    # logs info about each document evaluated.
    samples = collections.defaultdict(list)
    # tracks all Instances/requests a model must generate output on.
    requests = collections.defaultdict(list)
    # Aggregated task scores presented with groups
    results_agg = collections.defaultdict(dict)
    # Aggregated groups scores only
    _groups_agg = collections.defaultdict(dict)
    # stores the amount to pad out reqs per req. type so that
    # number of fwd passes per distributed rank is equal
    padding_requests = collections.defaultdict(int)
    # store the hierarchy to do proper ordering
    task_hierarchy = collections.defaultdict(list)
    # store the ordering of tasks and groups
    _task_order = collections.defaultdict(int)
    task_group_alias = collections.defaultdict(dict)
    # store num-fewshot value per task
    num_fewshot = collections.defaultdict(int)
    # Getting the rank settings
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    eval_logger.info(f"Running on rank {global_rank} (local rank {local_rank})")

    def _infer_task_request_type(task_obj: Task) -> Optional[str]:
        if task_obj.instances:
            return task_obj.instances[0].request_type

        output_type = getattr(task_obj, "OUTPUT_TYPE", None)
        if output_type == "multiple_choice":
            return "loglikelihood"
        if isinstance(output_type, str):
            return output_type
        return None

    # get lists of group hierarchy and each type of request
    eval_tasks = get_task_list(task_dict)
    name_to_task = {}
    if not log_samples:
        if not all("bypass" not in getattr(task_output.task, "_metric_fn_list", {}).keys() for task_output in eval_tasks):
            raise ValueError("log_samples must be True for 'bypass' metric-only tasks")

    if distributed_executor_backend == "accelerate":
        if not hasattr(lm, "accelerator"):
            lm.accelerator = Accelerator()
    else:
        # Torchrun/native path: auto-init a process group for multi-rank runs
        # whose model backend never called init_process_group (e.g. diffusers
        # video-gen models), so evaluator collectives don't crash. gloo needs no
        # GPU. Gated out of the accelerate path on purpose: pre-initializing here
        # would make Accelerator() adopt this gloo group instead of building NCCL,
        # silently running GPU collectives on CPU.
        if world_size > 1 and dist.is_available() and not dist.is_initialized():
            if os.environ.get("MASTER_ADDR") and os.environ.get("MASTER_PORT"):
                dist.init_process_group(backend="gloo")
                eval_logger.info(f"evaluator: auto-initialized gloo process group (world={world_size})")
            else:
                eval_logger.warning(
                    f"evaluator: WORLD_SIZE={world_size} but MASTER_ADDR/MASTER_PORT are unset; skipping torch.distributed auto-init. Distributed collectives will fail unless the model backend initializes the process group itself."
                )

    # Inject rank/world_size into the model so that logging (tqdm disable)
    # and rank-conditional logic work on non-zero ranks.  Many simple models
    # only read LOCAL_RANK for device binding and leave _rank/_world_size
    # at their defaults (0, 1).
    if world_size > 1:
        lm._rank = global_rank
        lm._world_size = world_size

    task_limits = {}
    if performance_recorder is not None:
        performance_recorder.set_resource("score_scope", "wall time for document loading, normalization, scoring, sample collection and worker join")
    for task_output in eval_tasks:
        task = task_output.task
        task_name = task_output.task_name
        task.args = cli_args

        name_to_task[task_name] = task

        if type(task) is tuple:
            group_name, task = task
            task_hierarchy[group_name].append(task_name)
            versions[group_name] = "N/A"
        else:
            group_name = None
            task_hierarchy[task_name] = []

        if task is None:
            continue

        versions[task_name] = task.VERSION
        configs[task_name] = dict(task.dump_config())

        if "num_fewshot" in configs[task_name]:
            n_shot = configs[task_name]["num_fewshot"]
        else:
            n_shot = 0
        num_fewshot[task_name] = n_shot

        if "task_alias" in configs[task_name]:
            task_group_alias[task_name] = configs[task_name]["task_alias"]

        if ("group_alias" in configs[task_name]) and (group_name not in task_group_alias) and (group_name is not None):
            task_group_alias[group_name] = configs[task_name]["group_alias"]

        task_limit = get_sample_size(task, limit)
        task_limits[task_name] = task_limit
        with _performance_phase(performance_recorder, "request_build"):
            task.build_all_requests(
                limit=task_limit,
                offset=offset,
                rank=global_rank,
                world_size=world_size,
                cache_requests=cache_requests,  # later we will add them
                rewrite_requests_cache=rewrite_requests_cache,
                system_instruction=system_instruction,
                apply_chat_template=apply_chat_template,
                fewshot_as_multiturn=fewshot_as_multiturn,
                chat_template=getattr(lm, "apply_chat_template") if apply_chat_template else None,
                tokenizer_name=getattr(lm, "tokenizer_name", "") if apply_chat_template else "",
            )
        if performance_recorder is not None:
            built_instances, selected_documents, padding_instances = _request_count_summary(task.instances)
            performance_recorder.increment("built_instances", built_instances)
            performance_recorder.increment("selected_documents", selected_documents)
            if padding_instances:
                performance_recorder.increment("padding_instances", padding_instances)
        eval_logger.debug(f"Task: {task_output.task_name}; number of requests on this rank: {len(task._instances)}")
        if write_out:
            eval_logger.warning(
                "DEPRECATION WARNING: --write_out is deprecated and will be removed in v0.5.0. "
                "Use --log_samples instead for saving model outputs and debugging. "
                "The write_out flag only prints the first few documents and impacts performance."
            )
            print_writeout(task)
        # aggregate Instances by LM method requested to get output.
        for instance in task.instances:
            reqtype = instance.request_type
            requests[reqtype].append(instance)

        if world_size > 1:
            if distributed_executor_backend == "accelerate":
                instances_rnk = torch.tensor(len(task._instances), device=lm.device)
                gathered_item = lm.accelerator.gather(instances_rnk).cpu().detach().numpy().tolist()
            elif distributed_executor_backend == "torchrun":
                instances_rnk = torch.tensor([len(task._instances)], device=lm.device)
                gathered_item = torch.zeros(world_size, dtype=instances_rnk.dtype, device=lm.device)
                dist.all_gather_into_tensor(gathered_item, instances_rnk)
                gathered_item = gathered_item.cpu().detach().numpy().tolist()
            else:
                raise ValueError(f"Invalid distributed_executor_backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'.")

            # "multiple_choice" task types dispatch "loglikelihood" requests.
            local_reqtype = _infer_task_request_type(task)
            reqtype = local_reqtype
            if dist.is_available() and dist.is_initialized():
                gathered_reqtypes = [None] * world_size
                dist.all_gather_object(gathered_reqtypes, local_reqtype)
                reqtype = next((rt for rt in gathered_reqtypes if rt is not None), None)

            # compute number of pseudo-batches to pad with (FSDP/DDP require even batches among ranks)
            numpad = max(gathered_item) - gathered_item[lm.rank]
            if reqtype is None:
                eval_logger.warning(f"Task: {task_output.task_name}; unable to infer request type on rank {global_rank}, skipping padding computation.")
            else:
                # todo: may not account for padding in cases like SquadV2 which has multiple req types
                padding_requests[reqtype] += numpad

    ### Run LMM on inputs, get all outputs ###
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        local_reqtypes = list(requests.keys())
        gathered_reqtypes = [None] * world_size
        dist.all_gather_object(gathered_reqtypes, local_reqtypes)
        canonical_reqtypes = []
        for rank_reqtypes in gathered_reqtypes:
            if not rank_reqtypes:
                continue
            for reqtype in rank_reqtypes:
                if reqtype not in canonical_reqtypes:
                    canonical_reqtypes.append(reqtype)
    else:
        canonical_reqtypes = list(requests.keys())

    prefetched_scores = {}
    can_prefetch = (
        judge_prefetch
        and world_size == 1
        and getattr(lm, "world_size", 1) == 1
        and not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
        and eval_server_launcher is None
        and response_cache is None
        and callable(getattr(lm, "generate_until_with_callback", None))
    )
    # execute each type of request
    for reqtype in canonical_reqtypes:
        reqs = requests.get(reqtype, [])
        eval_logger.info("Running {} requests".format(reqtype))
        # create `K` copies of each request `req` based off `K = req.repeats`
        cloned_reqs = []
        pad_source = reqs[-1] if reqs else None
        for req in reqs:
            cloned_reqs.extend([req] * req.repeats)

        if (world_size > 1) and (padding_requests[reqtype] > 0):
            if pad_source is None:
                eval_logger.warning(f"Running {reqtype} requests but could not find a pad source request on rank {global_rank}; skipping rank padding.")
            else:
                created_padding_instances = 0
                for _ in range(padding_requests[reqtype]):
                    pad_instance = _clone_padding_request(pad_source)
                    cloned_reqs.extend([pad_instance] * pad_instance.repeats)
                    created_padding_instances += 1
                if performance_recorder is not None:
                    performance_recorder.increment("padding_instances", created_padding_instances)

        # run requests through model (with optional response cache)
        # Exit the inference timer before waiting for outstanding remote scores.
        overlap = nullcontext()
        if can_prefetch and reqtype == "generate_until":
            overlap = prefetch_judgments(eval_tasks, cli_args, process_docs_parallel, prefetched_scores, drain_phase=_performance_phase(performance_recorder, "score"))
        with overlap as on_response, _performance_phase(performance_recorder, "inference"):
            if reqtype == "generate_until_agentic":
                trace_mode = "basic"
                if cli_args is not None:
                    trace_mode = getattr(cli_args, "agentic_trace_mode", "basic")
                resps = _run_generate_until_agentic(
                    lm,
                    cloned_reqs,
                    agentic_trace_mode=trace_mode,
                    response_cache=response_cache,
                )
            elif response_cache is not None:
                resps = response_cache.execute(lm, reqtype, cloned_reqs)
            elif on_response is not None:
                resps = lm.generate_until_with_callback(cloned_reqs, on_response)
            else:
                resps = getattr(lm, reqtype)(cloned_reqs)
        if performance_recorder is not None:
            real_responses, _, padding_responses = _request_count_summary(cloned_reqs[: len(resps)])
            performance_recorder.increment("inference_dispatches")
            performance_recorder.increment("responses", real_responses)
            performance_recorder.increment("raw_outputs", real_responses)
            if padding_responses:
                performance_recorder.increment("padding_responses", padding_responses)

        for x, req in zip(resps, cloned_reqs):
            if reqtype == "loglikelihood":
                # Keep numeric (loss, is_greedy) pairs, including JSON lists
                # from the response cache, for the task's choice scorer.
                response, tc = x, None
            else:
                response, tc = unwrap_generation_output(x)
            req.resps.append(response)
            req.token_counts.append(tc)

        if is_budget_exceeded():
            eval_logger.warning("Token budget reached after '{}' requests. Skipping remaining request types.", reqtype)
            break

        if world_size > 1:
            if distributed_executor_backend == "accelerate":
                lm.accelerator.wait_for_everyone()
            elif distributed_executor_backend == "torchrun":
                dist.barrier()
            else:
                raise ValueError(f"Invalid distributed_executor_backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'.")

    # Cleaning lm's cuda memory if you are launching llm as judge in local
    with _performance_phase(performance_recorder, "reset"):
        lm.clean()
    _raise_on_failed_requests(eval_tasks)
    RANK = global_rank
    WORLD_SIZE = world_size
    if eval_server_launcher is not None and RANK == 0:
        eval_server_launcher.launch()

    if world_size > 1:
        if distributed_executor_backend == "accelerate":
            lm.accelerator.wait_for_everyone()
        elif distributed_executor_backend == "torchrun":
            dist.barrier()

    ### Postprocess outputs ###
    # TODO: del model here, maybe (idea: allow user to specify device of e.g. reward model separately)

    # When a task opts in via `auto_strip_thinking`, prepend a StripThinkingFilter to
    # the FRONT of each existing filter ensemble's chain so answer-extraction filters
    # (take_first / regex / multi_choice_regex) receive text with the <think>/<thinking>
    # reasoning blocks already removed. We deliberately do NOT add a sibling ensemble:
    # FilterEnsembles do not chain (each reads raw inst.resps and writes its own
    # filtered_resps key), so a sibling would leave extraction filters seeing un-stripped
    # text and would create a new scored key holding an unselected list.
    from lmms_eval.filters.transformation import StripThinkingFilter

    for task_output in eval_tasks:
        task = task_output.task
        if not hasattr(task, "_filters"):
            continue
        if not getattr(getattr(task, "config", None), "auto_strip_thinking", False):
            continue
        # Skip when reasoning_tags is already configured (task or CLI): the scoring loop
        # below strips those blocks, so auto-stripping here would double-strip.
        cli_reasoning_tags = getattr(cli_args, "reasoning_tags", None) if cli_args else None
        task_reasoning_tags = getattr(task.config, "reasoning_tags", None)
        if parse_reasoning_tags_config(cli_value=cli_reasoning_tags, task_value=task_reasoning_tags) is not None:
            continue
        for ensemble in task._filters:
            ensemble.filters.insert(0, StripThinkingFilter())

    for task_output in eval_tasks:
        task = task_output.task
        task_limit = task_limits[task_output.task_name]
        with _performance_phase(performance_recorder, "filter_and_normalize"):
            task.apply_filters()
        set_task_context(task_output.task_name)

        ### Collect values of metrics on all datapoints ###
        # # unpack results and sort back in order and return control to Task
        # TODO: make it possible to use a different metric per filter
        # Pre-process task.instances to group by doc_id
        instances_by_doc_id = collections.defaultdict(list)
        for instance in task.instances:
            instances_by_doc_id[instance.doc_id].append(instance)
        # Sort instances within each group
        for instances in instances_by_doc_id.values():
            instances.sort(key=lambda x: x.idx)
        # iterate over different filters used
        local_filter_keys = list(task.instances[0].filtered_resps.keys()) if task.instances else []
        if WORLD_SIZE > 1 and dist.is_available() and dist.is_initialized():
            gathered_filter_keys = [None] * WORLD_SIZE
            dist.all_gather_object(gathered_filter_keys, local_filter_keys)
            filter_keys = []
            for rank_keys in gathered_filter_keys:
                if not rank_keys:
                    continue
                for filter_key in rank_keys:
                    if filter_key not in filter_keys:
                        filter_keys.append(filter_key)
        else:
            filter_keys = local_filter_keys

        if len(filter_keys) == 0:
            eval_logger.warning(f"Task: {task_output.task_name}; no filter keys available on rank {RANK}.")
            continue

        for filter_key in filter_keys:
            # Resolve reasoning tags for this task
            cli_reasoning_tags = getattr(cli_args, "reasoning_tags", None) if cli_args else None
            task_reasoning_tags = getattr(task.config, "reasoning_tags", None)
            reasoning_tags = parse_reasoning_tags_config(cli_value=cli_reasoning_tags, task_value=task_reasoning_tags)

            if cli_args is not None and not cli_args.process_with_media:
                doc_iterator = create_iterator(
                    enumerate(task.eval_docs_no_media),
                    rank=RANK,
                    limit=int(task_limit) if task_limit else None,
                    world_size=WORLD_SIZE,
                    offset=offset,
                )
            else:
                doc_iterator = task.doc_iterator(rank=RANK, limit=task_limit, world_size=WORLD_SIZE, offset=offset)
            doc_iterator_for_counting = (
                create_iterator(
                    range(len(task.test_docs())),
                    rank=RANK,
                    limit=task_limit,
                    world_size=WORLD_SIZE,
                    offset=offset,
                )
                if task.has_test_docs()
                else create_iterator(
                    range(len(task.validation_docs())),
                    rank=RANK,
                    limit=task_limit,
                    world_size=WORLD_SIZE,
                    offset=offset,
                )
            )
            total_docs = sum(1 for _ in doc_iterator_for_counting)
            pbar = tqdm(total=total_docs, desc="Postprocessing", disable=(RANK != 0))
            postprocess_started = time.perf_counter()

            normalized_outputs = 0

            def documents_to_process():
                nonlocal normalized_outputs
                for doc_id, doc in doc_iterator:
                    requests = instances_by_doc_id[doc_id]
                    # A partial rerun can leave a document in this rank's shard
                    # without any corresponding requests.
                    if not requests:
                        pbar.update(1)
                        continue
                    if performance_recorder is not None:
                        normalized_outputs += _request_count_summary(requests)[0]
                    yield doc_id, doc, requests

            def process_document(item):
                _, _, doc_requests = item
                return _process_document_results(
                    item,
                    task=task,
                    filter_key=filter_key,
                    reasoning_tags=reasoning_tags,
                    log_samples=log_samples,
                    prefetched=prefetched_scores.get(id(doc_requests[0])),
                )

            with _performance_phase(performance_recorder, "score"):
                processed_documents = _thread_map_ordered(
                    process_document,
                    documents_to_process(),
                    max_workers=process_docs_parallel,
                    on_complete=lambda: pbar.update(1),
                )
            if performance_recorder is not None:
                performance_recorder.increment("scored_documents", len(processed_documents))
                performance_recorder.increment("normalized_outputs", normalized_outputs)

            # Worker completion order is intentionally unconstrained. Commit
            # results only after restoring document order so metrics and sample
            # logs retain the serial evaluator's deterministic ordering.
            for processed in processed_documents:
                for metric_name, scores in processed.per_sample_scores.items():
                    task_output.per_sample_metrics[(metric_name, filter_key)].append(scores)
                if processed.logged_sample is not None:
                    task_output.logged_samples.append(processed.logged_sample)
                for metric, value in processed.metrics.items():
                    task_output.sample_metrics[(metric, filter_key)].append(value)
            task_output.sample_len = len(processed_documents)

            pbar.close()
            if RANK == 0:
                elapsed = time.perf_counter() - postprocess_started
                eval_logger.info(f"Postprocessed {len(processed_documents)} docs for {task_output.task_name}/{filter_key} with {process_docs_parallel} worker(s) in {elapsed:.2f}s")
        set_task_context(None)

    if WORLD_SIZE > 1:
        # if multigpu, then gather data across all ranks to rank 0
        # first gather logged samples across all ranks
        for task_output in eval_tasks:
            if log_samples:
                # for task_name, task_samples in list(samples.items()):
                full_samples = [None] * WORLD_SIZE if RANK == 0 else None
                per_rank_samples = []
                for sample in task_output.logged_samples:
                    per_rank_samples.append(sample)

                torch.distributed.gather_object(
                    obj=per_rank_samples,
                    object_gather_list=full_samples,
                    dst=0,
                )

                if RANK == 0:
                    task_output.logged_samples = list(itertools.chain.from_iterable(full_samples))

            # then sum the number of scored documents across all ranks
            sample_lens = [None] * WORLD_SIZE if RANK == 0 else None
            torch.distributed.gather_object(
                obj=task_output.sample_len or 0,
                object_gather_list=sample_lens,
                dst=0,
            )
            if RANK == 0:
                task_output.sample_len = sum(sample_lens)

            # then collect metrics across all ranks
            # All ranks must iterate over metric keys in the SAME order,
            # otherwise gather_object calls will misalign values between keys.
            # Gather all keys, merge, sort, and broadcast a canonical order.
            # this important when returning many keys from a benchmark, to avoid misalignments between ranks.
            all_metric_keys = list(task_output.sample_metrics.keys())
            gathered_keys = [None] * WORLD_SIZE if RANK == 0 else None
            torch.distributed.gather_object(
                obj=all_metric_keys,
                object_gather_list=gathered_keys,
                dst=0,
            )

            if RANK == 0:
                all_keys_set = set()
                for rank_keys in gathered_keys:
                    if rank_keys:
                        all_keys_set.update(rank_keys)
                canonical_keys = sorted(all_keys_set, key=lambda x: str(x))
            else:
                canonical_keys = None

            broadcast_list = [canonical_keys] if RANK == 0 else [None]
            torch.distributed.broadcast_object_list(broadcast_list, src=0)
            canonical_keys = broadcast_list[0]

            for metrics in canonical_keys:
                if metrics in task_output.sample_metrics:
                    pre_gather = task_output.sample_metrics[metrics]
                else:
                    pre_gather = []

                metric_list = [None] * WORLD_SIZE if RANK == 0 else None
                torch.distributed.gather_object(
                    obj=pre_gather,
                    object_gather_list=metric_list,
                    dst=0,
                )
                if RANK == 0:
                    task_output.sample_metrics[metrics] = list(itertools.chain.from_iterable(metric_list))

            # gather per_sample_metrics for stability metrics (same canonical ordering)
            all_ps_keys = list(task_output.per_sample_metrics.keys())
            gathered_ps_keys = [None] * WORLD_SIZE if RANK == 0 else None
            torch.distributed.gather_object(
                obj=all_ps_keys,
                object_gather_list=gathered_ps_keys,
                dst=0,
            )

            if RANK == 0:
                all_ps_set = set()
                for rank_keys in gathered_ps_keys:
                    if rank_keys:
                        all_ps_set.update(rank_keys)
                canonical_ps_keys = sorted(all_ps_set, key=lambda x: str(x))
            else:
                canonical_ps_keys = None

            broadcast_ps = [canonical_ps_keys] if RANK == 0 else [None]
            torch.distributed.broadcast_object_list(broadcast_ps, src=0)
            canonical_ps_keys = broadcast_ps[0]

            for metrics in canonical_ps_keys:
                if metrics in task_output.per_sample_metrics:
                    pre_gather = task_output.per_sample_metrics[metrics]
                else:
                    pre_gather = []

                metric_list = [None] * WORLD_SIZE if RANK == 0 else None
                torch.distributed.gather_object(
                    obj=pre_gather,
                    object_gather_list=metric_list,
                    dst=0,
                )
                if RANK == 0:
                    task_output.per_sample_metrics[metrics] = list(itertools.chain.from_iterable(metric_list))

        dist.barrier()  # Ensure all processes are synced before proceeding

    if RANK == 0:
        if eval_server_launcher is not None:
            eval_server_launcher.clean()
        ### Aggregate results over all datapoints ###
        # aggregate results ; run bootstrap CIs
        for task_output in eval_tasks:
            with _performance_phase(performance_recorder, "aggregate"):
                task_output.calculate_aggregate_metric(bootstrap_iters=bootstrap_iters)
            with _performance_phase(performance_recorder, "aggregate"):
                task_output.calculate_clt_aggregate_metric()
            with _performance_phase(performance_recorder, "aggregate"):
                task_output.calculate_stability_metrics()
        with _performance_phase(performance_recorder, "aggregate"):
            (
                results,
                samples,
                configs,
                versions,
                num_fewshot,
                higher_is_better,
            ) = consolidate_results(eval_tasks)

        ### Calculate group metrics ###
        if bool(results):
            # Resolve output dirs for group hooks if cli_args carries them
            _output_dir = output_dir
            _model_output_dir = model_output_dir
            _sample_files = sample_files
            if _output_dir is None and cli_args is not None:
                _output_dir = getattr(cli_args, "output_path", None)
            if _sample_files is None and cli_args is not None:
                _sample_files = getattr(cli_args, "sample_files", None)
            with _performance_phase(performance_recorder, "aggregate"):
                results, versions, show_group_table, *_ = consolidate_group_results(
                    results,
                    versions,
                    task_dict,
                    samples=samples,
                    configs=configs,
                    output_dir=_output_dir,
                    model_output_dir=_model_output_dir,
                    sample_files=_sample_files,
                )

        with _performance_phase(performance_recorder, "aggregate"):
            results_agg, group_agg = prepare_print_tasks(task_dict, results)
        with _performance_phase(performance_recorder, "aggregate"):
            subtask_list = get_subtask_list(task_dict)

        # collect all higher_is_better values for metrics
        # in the group's subtasks.
        # TODO: clean this up ; unify with the below metric_list loop?
        _higher_is_better = {}
        for group, task_list in subtask_list.items():
            if len(task_list) != 0:  # subtask list will list "task_name": [] for solo tasks
                for task in task_list:
                    for m, h in higher_is_better[task].items():
                        if m not in _higher_is_better.keys():
                            _higher_is_better[m] = h

                        if m in _higher_is_better and _higher_is_better[m] is not None and _higher_is_better[m] != h:
                            eval_logger.warning(f"Higher_is_better values for metric {m} in group {group} are not consistent. Defaulting to None.")
                            _higher_is_better[m] = None
                higher_is_better[group] = _higher_is_better

        results_dict = {
            "results": dict(results_agg.items()),
            **({"groups": dict(group_agg.items())} if (bool(group_agg) & show_group_table) else {}),
            "group_subtasks": dict(reversed(subtask_list.items())),
            "configs": dict(sorted(configs.items())),
            "versions": dict(sorted(versions.items())),
            "n-shot": dict(sorted(num_fewshot.items())),
            "higher_is_better": dict(sorted(higher_is_better.items())),
            "n-samples": {
                task_output.task_name: {
                    "original": len(task_output.task.eval_docs),
                    "effective": min(
                        task_limits[task_output.task_name] if task_limits[task_output.task_name] is not None else len(task_output.task.eval_docs),
                        len(task_output.task.eval_docs),
                    ),
                }
                for task_output in eval_tasks
            },
        }
        if log_samples:
            results_dict["samples"] = dict(samples)
    else:
        results_dict = None

    if WORLD_SIZE > 1:
        # if muti-gpu, wait for all processes to finish
        if distributed_executor_backend == "accelerate":
            # this should work for torchrun as well since it internally calls torch.distributed.barrier()
            Accelerator().wait_for_everyone()
        elif distributed_executor_backend == "torchrun":
            dist.barrier()
        else:
            raise ValueError(f"Invalid distributed_executor_backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'.")

    return results_dict


def request_caching_arg_to_dict(cache_requests: str) -> dict:
    request_caching_args = {
        "cache_requests": cache_requests in {"true", "refresh"},
        "rewrite_requests_cache": cache_requests == "refresh",
        "delete_requests_cache": cache_requests == "delete",
    }

    return request_caching_args
