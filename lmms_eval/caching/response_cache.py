"""Unified response-level cache for lmms-eval.

Local SQLite writers (WAL mode) + JSONL write-ahead audit log.
Shared databases are closed snapshots published by atomic replacement; readers
pin a private local copy before opening it with immutable=1.
Caches only deterministic requests (temperature=0, do_sample=False).
Write order: JSONL append+fsync -> SQLite upsert (crash-safe).

Activation::

    python -m lmms_eval --model ... --tasks ... --use_cache /path/to/cache

Cache key: sha256(request_type, task_name, doc_id, idx, canonical gen_kwargs,
           content_hash, task_fingerprint, model_fingerprint_hash).

File layout::

    {cache_root}/
      cache.db                 # consolidated root DB
      cache.audit.jsonl
      runs/
        {run_id}/
          rank_{r}.db          # per-rank writes
          rank_{r}.audit.jsonl

Setup: ``ResponseCache.create(cache_root, model=..., model_args=..., task_dict=...)``
Teardown: ``cache.finalize(success=True, ...)``
"""

import hashlib
import inspect
import json
import os
import re
import shutil
import socket
import sqlite3
import tempfile
import time
import urllib.parse
import uuid
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from glob import glob
from typing import Any, Dict, List, Optional, Union

import rfc8785
from loguru import logger as eval_logger

from lmms_eval.api.instance import GenerationResult, Instance, unwrap_generation_output
from lmms_eval.caching.fs_detect import FsType, detect_fs_type, find_local_scratch

CACHE_RELEVANT_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_new_tokens",
        "max_gen_toks",
        "do_sample",
        "num_beams",
        "until",
        "repetition_penalty",
        "n",
        "best_of",
        "num_return_sequences",
    }
)

_SCHEMA_VERSION = 3
_LAYERED_RUNS_DIRNAME = "runs"
_CACHE_RUN_ID_ENV_KEYS = ("LMMS_CACHE_RUN_ID", "SLURM_JOB_ID", "TORCHELASTIC_RUN_ID")
_LAYERED_READY_MARKER = ".ready"
_LAYERED_MERGED_MARKER = ".merged"
_LAYERED_LOCK_DIRNAME = ".merge.lock"
_CHECKPOINT_INTERVAL = 256  # responses between crash-safety checkpoints
_CHECKPOINT_INTERVAL_ENV = "LMMS_CACHE_CHECKPOINT_INTERVAL"

_FUNC_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+>")


def _get_env_int(name: str, default: int, minimum: int = 1) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def _get_env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def _short_hash(value: str) -> str:
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _snapshot_model_identity(value: dict) -> tuple[dict, str]:
    if type(value) is not dict or not value:
        raise ValueError("response cache model identity must be a nonempty dict")
    canonical = rfc8785.dumps(value).decode("utf-8")
    return json.loads(canonical), canonical


def _sanitize_run_id(run_id: str) -> str:
    safe = []
    for ch in str(run_id):
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("-")
    sanitized = "".join(safe).strip("-._")
    return sanitized or "run"


def _resolve_cache_run_id(world_size: int) -> str:
    for env_key in _CACHE_RUN_ID_ENV_KEYS:
        env_value = os.environ.get(env_key)
        if env_value:
            return _sanitize_run_id(env_value)

    if world_size > 1:
        master_addr = os.environ.get("MASTER_ADDR", "master")
        master_port = os.environ.get("MASTER_PORT", "0")
        return _sanitize_run_id(f"{master_addr}-{master_port}-ws{world_size}")

    return uuid.uuid4().hex


def _touch_text(path: str, content: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


@contextmanager
def _merge_lock(lock_dir: str, timeout_seconds: int = 60, poll_interval_seconds: float = 1.0):
    os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            os.mkdir(lock_dir)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for cache merge lock: {lock_dir}")
            time.sleep(poll_interval_seconds)

    owner_path = os.path.join(lock_dir, "owner.json")
    try:
        _touch_text(
            owner_path,
            json.dumps(
                {
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "created_at": time.time(),
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
        )
        yield
    finally:
        try:
            if os.path.exists(owner_path):
                os.remove(owner_path)
        except OSError:
            pass
        try:
            os.rmdir(lock_dir)
        except OSError:
            pass


def _scratch_for(path: str) -> str:
    """Never create a mutable SQLite database on a network filesystem."""
    if detect_fs_type(path) == FsType.LOCAL:
        return os.path.dirname(os.path.abspath(path))
    scratch = find_local_scratch()
    if scratch is None:
        raise RuntimeError("ResponseCache requires local scratch; set LMMS_LOCAL_CACHE to a writable local directory with sufficient space")
    return scratch


def _publish_file(source: str, destination: str) -> None:
    """Publish closed bytes, never a SQLite connection, on the destination FS."""
    parent = os.path.dirname(os.path.abspath(destination))
    os.makedirs(parent, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".cache-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as target, open(source, "rb") as origin:
            shutil.copyfileobj(origin, target)
            # Preserve sharing permissions when replacing an existing snapshot.
            shutil.copymode(destination if os.path.exists(destination) else source, temporary)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _copy_closed_database(source: str, destination: str) -> None:
    """Copy a published snapshot. Legacy WAL files require an offline checkpoint.

    Publishers only replace snapshots, so opening the source pins one complete
    inode even if another run publishes while the copy is in progress.
    """
    for suffix in ("-wal", "-journal"):
        if os.path.exists(source + suffix):
            raise RuntimeError(f"Cache database has a journal: {source}. Stop old cache writers and checkpoint it locally before reuse.")
    shutil.copyfile(source, destination)


def canonicalize_gen_kwargs(gen_kwargs: Optional[dict]) -> str:
    """Normalize gen_kwargs for consistent hashing.

    Only includes keys that affect generation output.
    Coerces ``0.0`` to ``0`` so float/int variants hash identically.
    """
    if not gen_kwargs:
        return "{}"
    filtered = {}
    for k in sorted(gen_kwargs.keys()):
        if k in CACHE_RELEVANT_KEYS:
            v = gen_kwargs[k]
            if isinstance(v, float) and v == int(v):
                v = int(v)
            filtered[k] = v
    return json.dumps(filtered, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def is_deterministic(request_type: str, gen_kwargs: Optional[dict]) -> bool:
    """Check if a request produces deterministic output (safe to cache).

    ``loglikelihood`` is always deterministic.  For generation requests,
    returns False when ``temperature > 0`` (many backends sample implicitly)
    or ``do_sample=True``, or when multiple return sequences are requested.
    """
    if request_type == "loglikelihood":
        return True

    if gen_kwargs is None:
        gen_kwargs = {}

    temp = gen_kwargs.get("temperature", 0)
    if temp is None:
        temp = 0

    if isinstance(temp, (int, float)) and temp > 0:
        return False

    do_sample = gen_kwargs.get("do_sample", False)
    if do_sample:
        return False

    n = gen_kwargs.get("n", 1) or 1
    best_of = gen_kwargs.get("best_of", 1) or 1
    num_ret = gen_kwargs.get("num_return_sequences", 1) or 1
    if max(n, best_of, num_ret) > 1:
        return False

    return True


def extract_gen_kwargs(instance: Instance) -> dict:
    """Extract gen_kwargs dict from Instance.args.

    Relies on the invariant that gen_kwargs is the **only** ``dict``
    in the args tuple across all simple/chat model layouts.
    """
    for arg in instance.args:
        if isinstance(arg, dict):
            return arg
    return {}


def fingerprint_callable(fn) -> str:
    """Best-effort stable fingerprint for a callable (function/partial/lambda).

    Returns ``module.qualname|source_hash`` when source is available,
    falls back to ``repr()`` for lambdas and built-ins.
    """
    if fn is None:
        return "none"

    parts: list[str] = []

    actual_fn = fn
    partial_args: tuple = ()
    partial_kwargs: dict = {}
    if isinstance(fn, partial):
        actual_fn = fn.func
        partial_args = fn.args
        partial_kwargs = fn.keywords or {}

    module = getattr(actual_fn, "__module__", "unknown")
    qualname = getattr(actual_fn, "__qualname__", getattr(actual_fn, "__name__", "unknown"))
    parts.append(f"{module}.{qualname}")

    try:
        source = inspect.getsource(actual_fn)
        parts.append(hashlib.sha256(source.encode("utf-8")).hexdigest()[:16])
    except (OSError, TypeError):
        parts.append(repr(actual_fn))

    if partial_args or partial_kwargs:
        try:
            partial_repr = json.dumps({"args": list(partial_args), "kwargs": partial_kwargs}, sort_keys=True, default=str)
            parts.append(partial_repr)
        except (TypeError, ValueError):
            parts.append(f"partial({len(partial_args)},{len(partial_kwargs)})")

    return "|".join(parts)


def _extract_content_hash(instance: Instance) -> str:
    """Hash leading text arguments to prevent cache-key collisions.

    Some flows can issue multiple deterministic requests that share the same
    ``(task_name, doc_id, idx, gen_kwargs)`` while differing in prompt text.
    This is common in multi-round / agentic generation loops.

    We hash the leading consecutive string arguments (for example context and
    continuation) so those requests do not alias to the same cache entry.
    """
    args = instance.args
    text_parts = []
    for arg in args:
        if isinstance(arg, str):
            text_parts.append(arg)
        else:
            break
    if not text_parts:
        return ""
    raw = "\0".join(text_parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_cache_key(
    request_type: str,
    task_name: str,
    doc_id: Union[int, str],
    gen_kwargs: dict,
    idx: int = 0,
    task_fingerprint: str = "",
    content_hash: str = "",
    model_fingerprint_hash: str = "",
    eval_version: str = "",
) -> str:
    """Deterministic SHA-256 cache key for a model response.

    ``idx`` distinguishes multiple-choice options sharing the same ``doc_id``.
    ``content_hash`` distinguishes conditional vs unconditional loglikelihood
    requests that share the same (task_name, doc_id, idx).
    ``task_fingerprint`` enables automatic invalidation on YAML/prompt changes.
    ``model_fingerprint_hash`` ensures key-level model adapter isolation.
    ``eval_version`` isolates cache entries across lmms-eval releases.
    """
    payload = {
        "v": _SCHEMA_VERSION,
        "rt": request_type,
        "tn": task_name,
        "did": doc_id,
        "idx": idx,
        "gk": canonicalize_gen_kwargs(gen_kwargs),
    }
    if content_hash:
        payload["ch"] = content_hash
    if task_fingerprint:
        payload["tf"] = task_fingerprint
    if model_fingerprint_hash:
        payload["mfh"] = model_fingerprint_hash
    if eval_version:
        payload["ev"] = eval_version
    data = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _serialize_response(response: Any) -> str:
    return json.dumps(response, ensure_ascii=False, default=str)


_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS responses (
    cache_key     TEXT PRIMARY KEY,
    request_type  TEXT NOT NULL,
    task_name     TEXT NOT NULL,
    doc_id        INTEGER NOT NULL,
    idx           INTEGER NOT NULL DEFAULT 0,
    gen_kwargs    TEXT,
    response      TEXT NOT NULL,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_task_doc ON responses(task_name, doc_id);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class ResponseCache:
    """Unified response cache: SQLite (lookup) + JSONL (crash recovery).

    Supports an optional **shared read-only DB** for two-tier caching.
    When ``shared_db_path`` is provided, lookups check the local (writable)
    DB first, then fall back to a private local copy of the shared snapshot.
    All SQLite writes go exclusively to local storage. Shared snapshots may
    live on NFS; publication atomically replaces files without mutating the
    database opened by a reader.

    Write path: JSONL append+fsync -> SQLite upsert.
    On startup: replays JSONL tail into SQLite to recover incomplete writes.
    Skips caching for non-deterministic requests and error/empty responses.
    """

    @classmethod
    def create(
        cls,
        cache_root: str,
        *,
        model: str = "",
        model_args: Union[str, dict] = "",
        model_object: Any = None,
        task_dict: Optional[dict] = None,
        world_size: int = 1,
        global_rank: int = 0,
    ) -> "ResponseCache":
        from lmms_eval.utils import (
            get_lmms_eval_cache_version,
            hash_string,
            simple_parse_args_string,
        )

        path = os.path.abspath(cache_root)
        if cache_root.endswith(".db") and not os.path.isdir(path):
            cache_root, db_name = os.path.split(path)
        else:
            cache_root, db_name = path, "cache.db"
        target_db = os.path.join(cache_root, db_name)
        runs_dir = _LAYERED_RUNS_DIRNAME
        if db_name != "cache.db":
            # Scope rank recovery and merge locks even when jobs reuse a run ID.
            runs_dir = f"runs-{_short_hash(db_name)}"
            legacy_db = os.path.join(cache_root, "cache.db")
            if global_rank == 0 and not os.path.exists(target_db) and os.path.isfile(legacy_db):
                eval_logger.warning(f"ResponseCache: starting a separate cache at {target_db}. Earlier versions used {legacy_db}; pass --use_cache {legacy_db} explicitly to reuse it.")

        # Task fingerprints — recursively process nested groups so subtasks
        # get proper fingerprints instead of falling back to empty strings.
        task_fingerprints = {}
        if task_dict:

            def _collect_fingerprints(d):
                for tname, tobj in d.items():
                    if hasattr(tobj, "dump_config"):
                        cfg_str = json.dumps(tobj.dump_config(), sort_keys=True, default=str)
                        cfg_str = _FUNC_ADDR_RE.sub(">", cfg_str)
                        task_fingerprints[tname] = hash_string(cfg_str)[:16]
                    elif isinstance(tobj, dict):
                        _collect_fingerprints(tobj)

            _collect_fingerprints(task_dict)

        # Model fingerprint
        if isinstance(model_args, dict):
            model_args_fp = json.dumps(model_args, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
        elif isinstance(model_args, str):
            try:
                parsed = simple_parse_args_string(model_args)
            except Exception:
                parsed = model_args
            if isinstance(parsed, dict):
                model_args_fp = json.dumps(parsed, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
            else:
                model_args_fp = str(model_args)
        else:
            model_args_fp = str(model_args)
        model_fp = f"{model}|{model_args_fp}"
        effective_identity = None
        provider = getattr(type(model_object), "response_cache_identity", None) if model_object is not None else None
        if provider is not None:
            supplied = model_object.response_cache_identity()
            if supplied is not None:
                effective_identity, canonical_identity = _snapshot_model_identity(supplied)
                model_fp += "|effective_identity_v1:" + canonical_identity
        omnicompass = any(name.startswith("omnicompass_") for name in task_fingerprints)
        if omnicompass:
            from lmms_eval.tasks.omnicompass.data import model_identity, runtime_identity

            options = model_args if isinstance(model_args, dict) else simple_parse_args_string(model_args)
            evidence = {
                "model": model_identity(options.get("pretrained"), options.get("revision")),
                "runtime": runtime_identity(),
            }
            values = vars(model_object) if model_object is not None else {}
            loaded = values.get("_model", values.get("model"))
            config = getattr(loaded, "config", None)
            if config is not None:
                evidence["effective_dtype"] = str(getattr(loaded, "dtype", None))
                evidence["effective_attention"] = getattr(config, "_attn_implementation", None)
                evidence["resolved_revision"] = getattr(config, "_commit_hash", None)
            model_fp += "|" + json.dumps(evidence, sort_keys=True)
        model_hash = hash_string(model_fp)[:16]
        eval_version = get_lmms_eval_cache_version()

        # Create directories
        os.makedirs(cache_root, exist_ok=True)
        run_id = _resolve_cache_run_id(world_size)
        if omnicompass:
            # A restart must find unfinished rank shards even under a new job ID.
            identity = json.dumps([model_fp, task_fingerprints, world_size, eval_version], sort_keys=True)
            run_id = "omnicompass-" + hash_string(identity)[:24]
        run_dir = os.path.join(cache_root, runs_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        # Determine write paths based on FS type
        shared_db_path = target_db if os.path.exists(target_db) else None

        target_fs = detect_fs_type(cache_root)
        local_scratch = _scratch_for(target_db) if target_fs != FsType.LOCAL else None

        rank_db_name = f"rank_{global_rank}.db"
        rank_audit_name = f"rank_{global_rank}.audit.jsonl"

        if local_scratch is not None:
            scratch_root = os.path.join(local_scratch, "lmms_eval_cache", model_hash)
            scratch_root = os.path.join(scratch_root, hash_string(os.path.realpath(cache_root))[:16])
            scratch_dir = os.path.join(scratch_root, runs_dir, run_id)
            os.makedirs(scratch_dir, exist_ok=True)
            write_db = os.path.join(scratch_dir, rank_db_name)
            write_audit = os.path.join(scratch_dir, rank_audit_name)
            use_scratch = True
        else:
            write_db = os.path.join(run_dir, rank_db_name)
            write_audit = os.path.join(run_dir, rank_audit_name)
            use_scratch = False

        eval_logger.info(f"ResponseCache: target={target_db}, run={run_id}, rank={global_rank}/{world_size}, writes={'scratch' if use_scratch else 'direct'}")

        writer_lock = None
        if omnicompass:
            import portalocker

            writer_lock = portalocker.Lock(os.path.join(run_dir, f"rank_{global_rank}.lock"), timeout=1)
            writer_lock.acquire()
        try:
            # Merge shared progress even when returning to an older scratch node.
            if use_scratch:
                os.makedirs(os.path.dirname(write_db), exist_ok=True)
                remote_db = os.path.join(run_dir, rank_db_name)
                remote_audit = os.path.join(run_dir, rank_audit_name)
                if os.path.exists(remote_db):
                    if os.path.exists(write_db):
                        # Recover any WAL left by a killed worker on this local
                        # scratch node before combining it with the checkpoint.
                        recovered = sqlite3.connect(write_db)
                        try:
                            recovered.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        finally:
                            recovered.close()
                    cls.merge_shards([remote_db], write_db)
                if os.path.exists(remote_audit):
                    cls.merge_audit_logs([remote_audit], write_audit)
            instance = cls(
                db_path=write_db,
                audit_path=write_audit,
                model_fingerprint=model_fp,
                model_identity=effective_identity,
                task_fingerprints=task_fingerprints,
                shared_db_path=shared_db_path,
                eval_version=eval_version,
            )
        except BaseException:
            if writer_lock is not None:
                writer_lock.release()
            raise
        instance._writer_lock = writer_lock
        instance._strict_checkpoint = omnicompass
        # Store metadata for finalize()
        instance._cache_root = cache_root
        instance._target_db = target_db
        instance._run_id = run_id
        instance._run_dir = run_dir
        instance._global_rank = global_rank
        instance._world_size = world_size
        instance._use_scratch = use_scratch
        instance._checkpoint_interval = _get_env_int(_CHECKPOINT_INTERVAL_ENV, _CHECKPOINT_INTERVAL)
        instance._entries_since_checkpoint = 0
        if use_scratch:
            instance._remote_rank_db = os.path.join(run_dir, rank_db_name)
            instance._remote_rank_audit = os.path.join(run_dir, rank_audit_name)
        else:
            instance._remote_rank_db = None
            instance._remote_rank_audit = None
        return instance

    def __init__(
        self,
        db_path: str,
        audit_path: str,
        model_fingerprint: str = "",
        task_fingerprints: Optional[Dict[str, str]] = None,
        shared_db_path: Optional[str] = None,
        eval_version: str = "",
        model_identity: Optional[dict] = None,
    ):
        self.db_path = db_path
        self.audit_path = audit_path
        self.model_fingerprint = model_fingerprint
        self.model_identity = _snapshot_model_identity(model_identity)[0] if model_identity is not None else None
        self._model_fingerprint_hash = _short_hash(model_fingerprint)
        self._task_fingerprints: Dict[str, str] = task_fingerprints or {}
        self._eval_version = eval_version
        self.db: Optional[sqlite3.Connection] = None
        self._audit_file = None

        # Metadata set by create() for finalize()
        self._cache_root: Optional[str] = None
        self._target_db: Optional[str] = None
        self._run_id: str = ""
        self._run_dir: str = ""
        self._global_rank: int = 0
        self._world_size: int = 1
        self._use_scratch: bool = False
        self._remote_rank_db: Optional[str] = None
        self._remote_rank_audit: Optional[str] = None
        self._checkpoint_interval: int = _CHECKPOINT_INTERVAL
        self._entries_since_checkpoint: int = 0
        self._writer_lock = None
        self._strict_checkpoint = any(name.startswith("omnicompass_") for name in self._task_fingerprints)

        self._open_local_handles()

        # Optional shared (read-only) DB for two-tier caching.
        self._shared_db: Optional[sqlite3.Connection] = None
        self._shared_db_path = shared_db_path
        self._reader_scratch = None
        if shared_db_path and os.path.exists(shared_db_path):
            try:
                self._reader_scratch = tempfile.TemporaryDirectory(prefix="cache-reader-", dir=_scratch_for(self.db_path))
                pinned_path = os.path.join(self._reader_scratch.name, "snapshot.db")
                _copy_closed_database(shared_db_path, pinned_path)
                # A closed legacy WAL-mode database may retain its WAL header.
                # Normalize only the private local copy before opening immutable.
                connection = sqlite3.connect(pinned_path)
                try:
                    connection.execute("PRAGMA journal_mode=DELETE")
                finally:
                    connection.close()
                encoded_path = urllib.parse.quote(pinned_path, safe="/")
                self._shared_db = sqlite3.connect(f"file:{encoded_path}?mode=ro&immutable=1", uri=True, timeout=10)
                shared_count = self._shared_db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
                eval_logger.info(f"ResponseCache: shared DB loaded ({shared_count} entries): {shared_db_path}")
            except Exception as e:
                eval_logger.warning(f"ResponseCache: failed to open shared DB {shared_db_path}: {e}")
                if self._shared_db is not None:
                    self._shared_db.close()
                self._shared_db = None
                if self._reader_scratch is not None:
                    self._reader_scratch.cleanup()
                    self._reader_scratch = None

        self._hits = 0
        self._hits_shared = 0
        self._misses = 0
        self._skipped = 0

    def _open_local_handles(self) -> None:
        if detect_fs_type(self.db_path) != FsType.LOCAL:
            raise RuntimeError("ResponseCache requires known local storage for SQLite WAL; use ResponseCache.create() with local scratch")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.audit_path), exist_ok=True)
        self.db = sqlite3.connect(self.db_path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(_SCHEMA_SQL)

        if self.model_fingerprint:
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", ("model_fingerprint", self.model_fingerprint))
        # Explicit null clears a preceding participant's identity when shards merge.
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", ("model_identity", rfc8785.dumps(self.model_identity).decode("utf-8")))
        if self._model_fingerprint_hash:
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", ("model_fingerprint_hash", self._model_fingerprint_hash))
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", ("schema_version", str(_SCHEMA_VERSION)))
        if self._eval_version:
            row = self.db.execute("SELECT value FROM meta WHERE key = 'eval_version'").fetchone()
            if row and row[0] != self._eval_version:
                eval_logger.warning(f"ResponseCache: DB was last written by lmms-eval {row[0]}, current version is {self._eval_version}. Cache keys now include version — old entries will not match (safe, but no reuse).")
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", ("eval_version", self._eval_version))
        self.db.commit()
        self._replay_audit_log()
        if self._strict_checkpoint and os.path.exists(self.audit_path) and os.path.getsize(self.audit_path):
            with open(self.audit_path, "rb") as source:
                source.seek(-1, os.SEEK_END)
                needs_newline = source.read(1) != b"\n"
            if needs_newline:
                with open(self.audit_path, "a") as target:
                    target.write("\n")
        self._audit_file = open(self.audit_path, "a", encoding="utf-8")

    def _close_local_handles(self, checkpoint: bool = False) -> None:
        try:
            if self._audit_file and not self._audit_file.closed:
                self._audit_file.flush()
                os.fsync(self._audit_file.fileno())
                self._audit_file.close()
        except Exception:
            pass
        self._audit_file = None

        try:
            if self.db:
                if checkpoint:
                    try:
                        self.db.commit()
                        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except sqlite3.Error:
                        pass
                self.db.close()
        except Exception:
            pass
        self.db = None

    @staticmethod
    def _remove_sqlite_artifacts(db_path: str) -> None:
        for path in (db_path, f"{db_path}-wal", f"{db_path}-shm"):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass

    def _replay_audit_log(self) -> None:
        """Replay JSONL entries missing from SQLite (crash recovery)."""
        if not os.path.exists(self.audit_path):
            return

        replayed = 0
        try:
            with open(self.audit_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if not isinstance(rec, dict):
                            continue
                        if not rec.get("deterministic", True) or not rec.get("cache_key"):
                            continue
                        if self._decode_valid_response(rec["response"], rec["request_type"], rec["task_name"]) is None:
                            continue
                        cur = self.db.execute("SELECT response, request_type, task_name FROM responses WHERE cache_key = ?", (rec["cache_key"],))
                        existing = cur.fetchone()
                        if existing is None or self._decode_valid_response(*existing) is None:
                            self.db.execute(
                                "INSERT OR REPLACE INTO responses (cache_key, request_type, task_name, doc_id, idx, gen_kwargs, response, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                (rec["cache_key"], rec["request_type"], rec["task_name"], rec["doc_id"], rec.get("idx", 0), rec.get("gen_kwargs", "{}"), rec["response"], rec.get("created_at", time.time())),
                            )
                            replayed += 1
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue
            if replayed > 0:
                self.db.commit()
                eval_logger.info(f"ResponseCache: replayed {replayed} entries from audit log")
        except Exception as e:
            eval_logger.warning(f"ResponseCache: audit log replay failed: {e}")

    def _lookup(self, cache_key: str) -> Any:
        """Read valid responses only, including from caches written by older versions."""
        # 1. Check local (writable) DB
        cur = self.db.execute("SELECT response, request_type, task_name FROM responses WHERE cache_key = ?", (cache_key,))
        row = cur.fetchone()
        if row is not None:
            response = self._decode_valid_response(*row)
            if response is not None:
                return response
        # 2. Fall back to shared (read-only) DB
        if self._shared_db is not None:
            try:
                cur = self._shared_db.execute("SELECT response, request_type, task_name FROM responses WHERE cache_key = ?", (cache_key,))
                row = cur.fetchone()
                if row is not None:
                    response = self._decode_valid_response(*row)
                    if response is not None:
                        self._hits_shared += 1
                        return response
            except Exception:
                pass  # shared DB failure is non-fatal
        return None

    def _log_to_audit(
        self,
        request_type: str,
        task_name: str,
        doc_id: Union[int, str],
        idx: int,
        gen_kwargs: dict,
        response: Any,
        *,
        cache_key: str = "",
        deterministic: bool = True,
        task_fingerprint: str = "",
        content_hash: str = "",
        model_fingerprint_hash: str = "",
    ) -> None:
        """Append every response to the JSONL audit log regardless of determinism.

        This provides real-time observability (``tail -f``) for ALL model responses,
        including non-deterministic ones that are never stored in SQLite.
        """
        now = time.time()
        record = {
            "cache_key": cache_key,
            "fingerprint_schema_version": _SCHEMA_VERSION,
            "request_type": request_type,
            "task_name": task_name,
            "doc_id": doc_id,
            "idx": idx,
            "gen_kwargs": canonicalize_gen_kwargs(gen_kwargs),
            "response": _serialize_response(response),
            "created_at": now,
            "deterministic": deterministic,
        }
        if task_fingerprint:
            record["task_fingerprint"] = task_fingerprint
        if content_hash:
            record["content_hash"] = content_hash
        if model_fingerprint_hash:
            record["model_fingerprint_hash"] = model_fingerprint_hash
        if self.model_identity is not None:
            record["model_identity"] = self.model_identity
        if self._eval_version:
            record["eval_version"] = self._eval_version
        line = json.dumps(record, ensure_ascii=False) + "\n"
        self._audit_file.write(line)
        self._audit_file.flush()
        os.fsync(self._audit_file.fileno())
        if self._strict_checkpoint and self._use_scratch:
            try:
                # An append-only shared journal persists each answer without
                # copying an ever-growing SQLite DB after every generation.
                with open(self._remote_rank_audit, "a", encoding="utf-8") as remote:
                    remote.write("\n" + line)
                    remote.flush()
                    os.fsync(remote.fileno())
            except OSError as exc:
                raise RuntimeError("Could not persist the OmniCompass response journal") from exc

    def _store(self, cache_key: str, request_type: str, task_name: str, doc_id: Union[int, str], idx: int, gen_kwargs: dict, response: Any) -> None:
        """Store a deterministic response in the SQLite cache (JSONL logging is handled separately by ``_log_to_audit``)."""
        now = time.time()
        gen_kwargs_str = canonicalize_gen_kwargs(gen_kwargs)
        response_str = _serialize_response(response)

        self.db.execute(
            "INSERT OR REPLACE INTO responses (cache_key, request_type, task_name, doc_id, idx, gen_kwargs, response, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (cache_key, request_type, task_name, doc_id, idx, gen_kwargs_str, response_str, now),
        )
        self.db.commit()

    @staticmethod
    def _extract_cacheable(response: Any) -> Any:
        """Extract the cache-safe payload from a model response.

        ``GenerationResult`` objects are reduced to their ``.text`` so that the
        cache stores only plain strings (token counts are ephemeral).
        """
        if isinstance(response, GenerationResult):
            return response.text
        return response

    @staticmethod
    def _is_valid_response(response: Any, request_type: str, task_name: str = "") -> bool:
        if response is None:
            return False
        if request_type == "loglikelihood":
            return isinstance(response, (list, tuple)) and len(response) == 2
        text, counts = unwrap_generation_output(response)
        if isinstance(response, (list, tuple)) and counts is None:
            # Mixed sequences can be stringified by the adapter, hiding a failed round.
            return all(ResponseCache._is_valid_response(item, request_type, task_name) for item in response)
        response = text
        if isinstance(response, str):
            stripped = response.strip()
            if stripped == "" or stripped.startswith(("[LMMS_EVAL_REQUEST_FAILED", "[LMMS_EVAL_BUDGET_EXCEEDED]", "[GENERATION_FAILED]")):
                return False
        if isinstance(response, str) and task_name.startswith("omnicompass_"):
            try:
                decoded = json.loads(response)
            except (ValueError, TypeError):
                decoded = None
            if isinstance(decoded, dict) and set(decoded) == {"api_response"}:
                record = decoded["api_response"]
                if not isinstance(record, dict):
                    return False
                status = record.get("status_code")
                if not isinstance(status, int):
                    return False
                if not 200 <= status < 300:
                    body = record.get("body")
                    from lmms_eval.tasks.omnicompass.metrics import is_content_policy_error

                    return isinstance(body, dict) and is_content_policy_error(json.dumps(body.get("error", body)))
        return True

    @classmethod
    def _decode_valid_response(cls, stored: str, request_type: str, task_name: str = "") -> Any:
        """Apply the live-write validity policy to persisted JSON payloads."""
        try:
            response = json.loads(stored)
        except (json.JSONDecodeError, TypeError):
            return None
        return response if cls._is_valid_response(response, request_type, task_name) else None

    def execute(self, lm: Any, reqtype: str, requests: List[Instance]) -> list:
        """Check cache -> run model on misses -> store results -> return merged list.

        Maintains positional ordering so the caller can ``zip(resps, requests)``.
        """
        if not requests:
            return []

        if all(req.task_name.startswith("omnicompass_") for req in requests):
            batch_size = _get_env_int("OMNICOMPASS_CHECKPOINT_BATCH_SIZE", 1)
            if len(requests) > batch_size:
                return [result for start in range(0, len(requests), batch_size) for result in self.execute(lm, reqtype, requests[start : start + batch_size])]

        results: list = [None] * len(requests)
        uncached: List[Instance] = []
        uncached_indices: List[int] = []

        for i, req in enumerate(requests):
            gen_kwargs = extract_gen_kwargs(req)

            if not is_deterministic(reqtype, gen_kwargs):
                uncached.append(req)
                uncached_indices.append(i)
                self._skipped += 1
                continue

            ch = _extract_content_hash(req)
            tf = self._task_fingerprints.get(req.task_name, "")
            cache_key = compute_cache_key(
                request_type=reqtype,
                task_name=req.task_name,
                doc_id=req.doc_id,
                gen_kwargs=gen_kwargs,
                idx=req.idx,
                content_hash=ch,
                task_fingerprint=tf,
                model_fingerprint_hash=self._model_fingerprint_hash,
                eval_version=self._eval_version,
            )
            cached = self._lookup(cache_key)
            if cached is not None:
                results[i] = cached
                self._hits += 1
            else:
                uncached.append(req)
                uncached_indices.append(i)
                self._misses += 1

        n_hit_this_batch = len(requests) - len(uncached)
        if n_hit_this_batch > 0:
            eval_logger.info(f"ResponseCache: {n_hit_this_batch}/{len(requests)} cache hits ({self._skipped} non-deterministic skipped)")

        if uncached:
            new_resps = getattr(lm, reqtype)(uncached)
            strict_responses = all(req.task_name.startswith("omnicompass_") for req in uncached)
            if strict_responses:
                new_resps = list(new_resps)
            if strict_responses and len(new_resps) != len(uncached):
                raise ValueError("Model returned a different number of responses than requests")
            for idx_pos, req, resp in zip(uncached_indices, uncached, new_resps):
                results[idx_pos] = resp
                cacheable = self._extract_cacheable(resp)
                gen_kwargs = extract_gen_kwargs(req)
                deterministic = is_deterministic(reqtype, gen_kwargs)
                valid = self._is_valid_response(cacheable, reqtype, req.task_name)
                ch = _extract_content_hash(req)
                tf = self._task_fingerprints.get(req.task_name, "")
                cache_key = (
                    compute_cache_key(
                        request_type=reqtype,
                        task_name=req.task_name,
                        doc_id=req.doc_id,
                        gen_kwargs=gen_kwargs,
                        idx=req.idx,
                        content_hash=ch,
                        task_fingerprint=tf,
                        model_fingerprint_hash=self._model_fingerprint_hash,
                        eval_version=self._eval_version,
                    )
                    if deterministic
                    else ""
                )
                self._log_to_audit(
                    reqtype,
                    req.task_name,
                    req.doc_id,
                    req.idx,
                    gen_kwargs,
                    cacheable,
                    cache_key=cache_key if valid else "",
                    deterministic=deterministic,
                    task_fingerprint=tf,
                    content_hash=ch,
                    model_fingerprint_hash=self._model_fingerprint_hash,
                )
                if deterministic and valid:
                    self._store(cache_key, reqtype, req.task_name, req.doc_id, req.idx, gen_kwargs, cacheable)
                    if self._use_scratch:
                        self._entries_since_checkpoint += 1
                        if self._entries_since_checkpoint >= self._checkpoint_interval:
                            self._checkpoint_to_run_dir()
        else:
            eval_logger.info(f"ResponseCache: all {len(requests)} requests served from cache — skipping model inference")

        return results

    def _checkpoint_to_run_dir(self) -> None:
        """Copy current scratch DB to the run directory for crash safety."""
        if not self._use_scratch or not self._remote_rank_db:
            return
        try:
            self.db.commit()
            with tempfile.TemporaryDirectory(prefix="cache-checkpoint-", dir=_scratch_for(self.db_path)) as local:
                temporary = os.path.join(local, "checkpoint.db")
                target = sqlite3.connect(temporary)
                try:
                    self.db.backup(target)
                    target.execute("PRAGMA journal_mode=DELETE")
                finally:
                    target.close()
                _publish_file(temporary, self._remote_rank_db)
            if os.path.exists(self.audit_path) and self._remote_rank_audit:
                self._audit_file.flush()
                _publish_file(self.audit_path, self._remote_rank_audit)
            self._entries_since_checkpoint = 0
            eval_logger.debug(f"ResponseCache: checkpoint to {self._remote_rank_db}")
        except Exception as e:
            raise RuntimeError("Could not persist the response cache checkpoint") from e

    def get_stats(self) -> Dict[str, Any]:
        total_lookups = self._hits + self._misses
        stats = {
            "hits": self._hits,
            "hits_shared": self._hits_shared,
            "misses": self._misses,
            "skipped_non_deterministic": self._skipped,
            "hit_rate": self._hits / max(1, total_lookups),
            "total_cached_entries": self.db.execute("SELECT COUNT(*) FROM responses").fetchone()[0],
        }
        if self._shared_db is not None:
            try:
                stats["shared_cached_entries"] = self._shared_db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
            except Exception:
                stats["shared_cached_entries"] = "unavailable"
        return stats

    def close(self) -> None:
        self._close_local_handles()
        if self._writer_lock is not None:
            self._writer_lock.release()
            self._writer_lock = None
        try:
            if self._shared_db:
                self._shared_db.close()
                self._shared_db = None
        finally:
            if getattr(self, "_reader_scratch", None) is not None:
                self._reader_scratch.cleanup()
                self._reader_scratch = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def finalize(
        self,
        *,
        success: bool,
        dist_backend: str = "accelerate",
        accelerator: Any = None,
    ) -> None:
        """Log stats, close DB, barrier, and merge all rank shards into the target database.

        Call this once when cache writes end. Handles:
        - Stats logging
        - Closing the DB
        - Copying scratch writes to shared run directory
        - Distributed barriers before and after the merge
        - Rank-0 merge of all rank DBs into the target database
        - Marking the run as merged (artifacts remain available for recovery)
        """
        # 1. Log stats
        try:
            stats = self.get_stats()
            shared_info = f", {stats.get('hits_shared', 0)} from shared DB" if stats.get("hits_shared", 0) else ""
            eval_logger.info(f"ResponseCache stats: {stats['hits']} hits{shared_info}, {stats['misses']} misses, {stats['skipped_non_deterministic']} skipped, hit rate: {stats['hit_rate']:.1%}")
        except Exception:
            pass

        publish = success and self._cache_root is not None
        with ExitStack() as publication:
            try:
                with closing(self):
                    self._checkpoint_to_run_dir()
            finally:
                if publish:
                    # Only enter the second collective if the first succeeded.
                    # Both inherit the process group timeout.
                    barrier = partial(self._distributed_barrier, dist_backend, accelerator)
                    barrier()
                    publication.callback(barrier)

            # Even a peer with a pending exception must wait for lock cleanup
            # before its launcher can terminate the publisher.
            if publish and self._global_rank == 0:
                self._merge_run_to_root()

    @staticmethod
    def _distributed_barrier(dist_backend: str, accelerator: Any) -> None:
        """Execute a distributed barrier."""
        if dist_backend == "accelerate" and accelerator is not None:
            accelerator.wait_for_everyone()
        elif dist_backend == "torchrun":
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier()

    def _merge_run_to_root(self) -> None:
        """Rank-0 only: merge all rank DBs from the current run into the target database."""
        if not self._cache_root or not self._run_dir:
            return

        target_db = self._target_db or os.path.join(self._cache_root, "cache.db")
        target_audit = os.path.splitext(target_db)[0] + ".audit.jsonl"
        run_root = os.path.dirname(self._run_dir)
        lock_dir = os.path.join(run_root, _LAYERED_LOCK_DIRNAME)

        # Collect all rank DB/audit files from this run
        shard_dbs = sorted(glob(os.path.join(self._run_dir, "rank_*.db")))
        shard_audits = sorted(glob(os.path.join(self._run_dir, "rank_*.audit.jsonl")))

        # Also support legacy naming from older runs
        if not shard_dbs:
            shard_dbs = sorted(glob(os.path.join(self._run_dir, "cache.db.shard.*")))
            single_db = os.path.join(self._run_dir, "cache.db")
            if not shard_dbs and os.path.exists(single_db):
                shard_dbs = [single_db]
        if not shard_audits:
            shard_audits = sorted(glob(os.path.join(self._run_dir, "cache.db.audit.shard.*.jsonl")))
            single_audit = os.path.join(self._run_dir, "cache.audit.jsonl")
            if not shard_audits and os.path.exists(single_audit):
                shard_audits = [single_audit]

        if not shard_dbs and not shard_audits:
            eval_logger.info("ResponseCache: no rank artifacts to merge")
            return

        # Leave a recoverable ready marker even if the merge lock times out.
        _touch_text(os.path.join(self._run_dir, _LAYERED_READY_MARKER), f"{time.time():.6f}\n")
        try:
            with _merge_lock(lock_dir, timeout_seconds=60):
                # Merge current run
                if shard_dbs:
                    merged = ResponseCache.merge_shards(shard_dbs, target_db)
                    eval_logger.info(f"ResponseCache: merged {merged} entries from {len(shard_dbs)} rank(s) into {target_db}")
                if shard_audits:
                    merged_lines = ResponseCache.merge_audit_logs(shard_audits, target_audit)
                    eval_logger.info(f"ResponseCache: merged {merged_lines} audit entries into {target_audit}")

                # Mark merged
                _touch_text(os.path.join(self._run_dir, _LAYERED_MERGED_MARKER), f"{time.time():.6f}\n")

                # Opportunistically merge any other ready-but-unmerged runs
                self._merge_stale_runs(run_root, target_db, target_audit)

        except TimeoutError as exc:
            eval_logger.warning(f"ResponseCache: merge deferred, lock busy: {exc}")

    def _merge_stale_runs(self, run_root: str, target_db: str, target_audit: str) -> None:
        """Merge any previous runs that are ready but not yet merged."""
        for entry in sorted(os.scandir(run_root), key=lambda e: e.name):
            if not entry.is_dir() or entry.path == self._run_dir:
                continue
            ready = os.path.join(entry.path, _LAYERED_READY_MARKER)
            merged = os.path.join(entry.path, _LAYERED_MERGED_MARKER)
            if not os.path.exists(ready) or os.path.exists(merged):
                continue

            shard_dbs = sorted(glob(os.path.join(entry.path, "rank_*.db")))
            shard_audits = sorted(glob(os.path.join(entry.path, "rank_*.audit.jsonl")))
            # Legacy naming
            if not shard_dbs:
                shard_dbs = sorted(glob(os.path.join(entry.path, "cache.db.shard.*")))
                single = os.path.join(entry.path, "cache.db")
                if not shard_dbs and os.path.exists(single):
                    shard_dbs = [single]
            if not shard_audits:
                shard_audits = sorted(glob(os.path.join(entry.path, "cache.db.audit.shard.*.jsonl")))
                single = os.path.join(entry.path, "cache.audit.jsonl")
                if not shard_audits and os.path.exists(single):
                    shard_audits = [single]

            if shard_dbs:
                ResponseCache.merge_shards(shard_dbs, target_db)
            if shard_audits:
                ResponseCache.merge_audit_logs(shard_audits, target_audit)
            _touch_text(os.path.join(entry.path, _LAYERED_MERGED_MARKER), f"{time.time():.6f}\n")
            eval_logger.info(f"ResponseCache: merged stale run {entry.name}")

    @staticmethod
    def merge_shards(shard_paths: List[str], output_path: str) -> int:
        """Merge per-rank SQLite shards into a consolidated DB.

        Preserves valid existing entries and replaces invalid entries with valid retries.
        Creates ``output_path`` if it does not exist.

        Returns the number of entries inserted.
        """
        # Callers must serialize publishers (the run merger holds _merge_lock).
        # Failures before replacement leave the previous snapshot intact.
        with tempfile.TemporaryDirectory(prefix="cache-merge-", dir=_scratch_for(output_path)) as local:
            staged = os.path.join(local, "cache.db")
            if os.path.exists(output_path):
                _copy_closed_database(output_path, staged)
            local_shards = []
            for index, path in enumerate(shard_paths):
                if os.path.exists(path):
                    copied = os.path.join(local, f"rank_{index}.db")
                    _copy_closed_database(path, copied)
                    local_shards.append(copied)
            total = ResponseCache._merge_local_shards(local_shards, staged)
            _publish_file(staged, output_path)
            return total

    @staticmethod
    def _merge_local_shards(shard_paths: List[str], output_path: str) -> int:
        out_db = sqlite3.connect(output_path, timeout=30)
        try:
            out_db.execute("PRAGMA journal_mode=DELETE")
            out_db.executescript(_SCHEMA_SQL)

            total = 0
            for shard_path in shard_paths:
                if not os.path.exists(shard_path):
                    continue
                shard_db = sqlite3.connect(shard_path)
                try:
                    rows = shard_db.execute("SELECT cache_key, request_type, task_name, doc_id, idx, gen_kwargs, response, created_at FROM responses").fetchall()
                    for row in rows:
                        if ResponseCache._decode_valid_response(row[6], row[1], row[2]) is None:
                            continue
                        existing = out_db.execute("SELECT response, request_type, task_name FROM responses WHERE cache_key = ?", (row[0],)).fetchone()
                        if existing is not None and ResponseCache._decode_valid_response(*existing) is not None:
                            continue
                        try:
                            out_db.execute(
                                "INSERT OR REPLACE INTO responses (cache_key, request_type, task_name, doc_id, idx, gen_kwargs, response, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                row,
                            )
                            total += 1
                        except sqlite3.IntegrityError:
                            pass
                    # Copy meta table entries (model_fingerprint, schema_version, etc.)
                    meta_rows = shard_db.execute("SELECT key, value FROM meta").fetchall()
                    for key, value in meta_rows:
                        out_db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
                finally:
                    shard_db.close()

            out_db.commit()
            return total
        finally:
            out_db.close()

    @staticmethod
    def merge_audit_logs(audit_paths: List[str], output_path: str) -> int:
        """Merge per-rank JSONL audit logs into a single file.

        Appends entries from all ``audit_paths`` into ``output_path``,
        sorted by ``created_at`` timestamp.  Deduplicates by ``cache_key``
        for deterministic entries; non-deterministic entries are always kept.

        Returns the number of lines written.
        """
        entries: list = []
        seen_keys: set = set()
        for path in audit_paths:
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # Deduplicate deterministic entries by cache_key
                    ck = rec.get("cache_key", "")
                    if ck and rec.get("deterministic", True):
                        if ck in seen_keys:
                            continue
                        seen_keys.add(ck)
                    entries.append(rec)

        # Sort by created_at for chronological ordering
        entries.sort(key=lambda r: r.get("created_at", 0))

        written = 0
        with open(output_path, "a", encoding="utf-8") as out:
            if out.tell() and any(rec.get("task_name", "").startswith("omnicompass_") for rec in entries):
                out.write("\n")
            for rec in entries:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        return written
