"""Custom OmniLiveAct task loader.

OmniLiveAct's Hugging Face snapshot stores each task as a directory with
``case.json`` plus synchronized 1 fps JPEG frames, a 16 kHz WAV track, and the
original video. The stock ``ConfigurableTask.download`` cannot index this
directory layout, so this subclass resolves either a local data root
(``OMNILIVEACT_DATA`` / ``dataset_kwargs.data_root``) or downloads the pinned
Hugging Face snapshot and builds the 100-row test split in memory.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import datasets
import pyarrow as pa
from loguru import logger as eval_logger

from lmms_eval.api.task import ConfigurableTask

OMNILIVEACT_REPO_ID = "openbmb/OmniLiveAct"
OMNILIVEACT_DEFAULT_REVISION = "ea542f866a89689dadbe2f1551270fab00495600"


def _looks_like_data_root(path: Path) -> bool:
    return (path / "cases").is_dir() and any((path / "cases").glob("*/case.json"))


def _normalize_data_root(path: str | Path) -> Path:
    root = Path(path).expanduser()
    if _looks_like_data_root(root):
        return root
    if _looks_like_data_root(root / "data"):
        return root / "data"
    raise FileNotFoundError(f"OmniLiveAct data root {root!r} does not contain cases/*/case.json. Set OMNILIVEACT_DATA to the dataset's data/ directory (or the snapshot root containing data/).")


def resolve_omniliveact_data_root(dataset_kwargs: Optional[Dict[str, Any]] = None) -> Path:
    """Locate the OmniLiveAct ``data/`` directory (local override or HF snapshot)."""

    dataset_kwargs = dict(dataset_kwargs or {})
    explicit = dataset_kwargs.get("data_root") or os.environ.get("OMNILIVEACT_DATA", "").strip()
    if explicit:
        return _normalize_data_root(explicit)

    revision = dataset_kwargs.get("revision") or OMNILIVEACT_DEFAULT_REVISION
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id=OMNILIVEACT_REPO_ID,
        repo_type="dataset",
        revision=revision,
        allow_patterns=["data/**"],
    )
    return _normalize_data_root(snapshot)


def _build_rows(data_root: Path) -> List[Dict[str, Any]]:
    cases_root = data_root / "cases"
    case_dirs = sorted(p for p in cases_root.iterdir() if p.is_dir() and (p / "case.json").is_file())
    rows: List[Dict[str, Any]] = []
    for case_dir in case_dirs:
        meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
        source = meta.get("source") if isinstance(meta.get("source"), dict) else {}
        actions = [a for a in (meta.get("expected_actions") or []) if isinstance(a, dict)]
        turns = [t for t in (meta.get("question_turns") or []) if isinstance(t, dict)]
        instruction = meta.get("instruction") if isinstance(meta.get("instruction"), dict) else {}
        question_text = str(instruction.get("text") or meta.get("question_text") or (turns[0].get("text") if turns else ""))
        video_meta = meta.get("video") if isinstance(meta.get("video"), dict) else {}
        duration = float(video_meta.get("duration_sec") or meta.get("video_duration", 0.0) or 0.0)
        rows.append(
            {
                "case_id": str(meta["case_id"]),
                "slug": str(meta["slug"]),
                "case_dir": str(case_dir),
                "video_path": str(case_dir / "video.mp4"),
                "audio_path": str(case_dir / "audio_16k.wav"),
                "question_text": question_text,
                "system_prompt": str(meta.get("system_prompt", "")),
                "question_type": str(meta.get("question_type") or "single_trigger_single_call"),
                "trigger_type": str(meta.get("trigger_type") or ""),
                "benchmark": str(source.get("benchmark") or meta.get("benchmark") or ""),
                "task": str(source.get("task") or meta.get("task") or ""),
                "n_actions": len(actions),
                "n_turns": len(turns),
                "duration_sec": duration,
            }
        )
    if not rows:
        raise FileNotFoundError(f"no OmniLiveAct case.json files under {cases_root}")
    eval_logger.info(f"OmniLiveAct task: indexed {len(rows)} cases from {cases_root}")
    return rows


class OmniLiveActTask(ConfigurableTask):
    """OmniLiveAct task with directory-snapshot data preparation."""

    def __init__(self, *args, config=None, **kwargs):
        config = dict(config or {})
        config.pop("class", None)
        super().__init__(*args, config=config, **kwargs)

    def download(self, dataset_kwargs=None) -> None:
        dataset_kwargs = dict(dataset_kwargs or {})
        data_root = resolve_omniliveact_data_root(dataset_kwargs)
        rows = _build_rows(data_root)
        # Build directly from an Arrow table with an explicit deterministic
        # fingerprint: this skips Dataset fingerprinting, which has triggered
        # dill/pyarrow pickling bugs in some Python 3.12 environments.
        fingerprint = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:32]
        test_dataset = datasets.Dataset(pa.Table.from_pylist(rows), split="test", fingerprint=f"omniliveact-{fingerprint}")
        self.dataset = datasets.DatasetDict({"test": test_dataset})
        self.dataset_no_image = self.dataset
