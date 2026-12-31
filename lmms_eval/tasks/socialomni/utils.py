"""SocialOmni tasks for audio-bearing video models."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict
from loguru import logger
from sklearn.metrics import f1_score

from lmms_eval.api.task import ConfigurableTask


def _protocol(action: str, **kwargs: Any) -> Any:
    # SocialOmni uses top-level modules named "evaluate" and "client". Keep
    # these isolated from the framework's Hugging Face evaluate dependency.
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(Path(__file__).with_name("protocol.py")), action],
            input=json.dumps(kwargs),
            text=True,
        )
    )


class SocialOmniTask(ConfigurableTask):
    """Load the paper's frozen annotations, independently of the media mirror."""

    def __init__(self, config: dict[str, Any]) -> None:
        config = config.copy()
        config.pop("class")
        super().__init__(config=config)

    def download(self, dataset_kwargs: dict | None = None) -> None:
        """Build one split per task, including independent forced How requests."""
        kind = self.config.task.removeprefix("socialomni_")
        rows = _protocol("rows", kind=kind)
        self.dataset = DatasetDict({"test": Dataset.from_list(rows)})
        self.dataset_no_image = self.dataset
        logger.info("SocialOmni {} loaded {} examples", kind, len(rows))


@lru_cache(maxsize=2200)
def _prefix(level: str, name: str, cutoff: float) -> str:
    path = _protocol("prefix", level=level, name=name, cutoff=cutoff)
    logger.info("SocialOmni {} / {} resolved audio-video prefix ending at {} s", level, name, cutoff)
    return path


def doc_to_visual(doc: dict) -> list[str]:
    """Resolve media lazily so --limit only requires the selected clips."""
    return [_prefix(doc["level"], doc["name"], doc["cutoff"])]


def process_results(doc: dict, results: list[str]) -> dict:
    """Parse complete answers; judge every nonempty gold-positive continuation."""
    answer = results[0].strip()
    if doc["kind"] == "how":
        return {"qgold": _protocol("score", item=doc["item"], answer=answer) if answer else 0.0}

    label = answer.upper()
    if doc["kind"] == "when":
        label = {"A": "YES", "B": "NO", "YES": "YES", "NO": "NO"}.get(label, "")
    elif label not in {"A", "B", "C", "D"}:
        label = ""
    return {
        "accuracy": 100.0 * (label == doc["gold"]),
        "macro_f1": (doc["kind"], doc["gold"], label),
    }


def macro_f1(items: list[tuple[str, str, str]]) -> float:
    """Score the fixed label set even when a sample omits a class."""
    kinds, golds, predictions = zip(*items)
    labels = list("ABCD") if kinds[0] == "who" else ["YES", "NO"]
    return 100.0 * f1_score(golds, predictions, labels=labels, average="macro", zero_division=0)
