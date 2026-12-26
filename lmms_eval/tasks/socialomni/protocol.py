"""Bridge the official hosted-omni scripts to lmms-eval without importing them into the model process."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from portalocker import Lock


def rows(kind: str) -> list[dict]:
    """Use the official prompt cards, core annotations and cutoff rules."""
    import evaluate

    data = repo / "reproducibility/arxiv-v3/final_source/data"
    docs = []
    if kind == "who":
        for row in json.loads((data / "level_1/dataset.json").read_text()):
            prompt = "\n".join([evaluate.WHO, row["question"], *row["options"]])
            docs.append(
                dict(
                    kind=kind,
                    item=str(row["id"]),
                    level="level_1",
                    name=row["video_path"],
                    cutoff=evaluate.who_cutoff(row["question"]),
                    prompt=prompt,
                    gold=row["correct_answer"],
                )
            )
    else:
        annotations = json.loads((data / "level_2/annotations_200.json").read_text())
        for row in annotations["data"]:
            gold = evaluate.gold_when(row)
            if kind == "how" and gold != "YES":
                continue
            target = evaluate.participant(row)
            prompt = evaluate.WHEN.format(target=target) if kind == "when" else evaluate.HOW + "\nTarget participant: " + target
            docs.append(
                dict(
                    kind=kind,
                    item=row["video_id"],
                    level="level_2",
                    name=row["video_file"],
                    cutoff=evaluate.seconds(row["question_1"]["timestamp"]),
                    prompt=prompt,
                    gold=gold if kind == "when" else "",
                )
            )
    if len({doc["item"] for doc in docs}) != len(docs) or len(docs) != {"who": 2000, "when": 200, "how": 128}[kind]:
        raise ValueError(f"Unexpected SocialOmni {kind} split")
    return docs


def prefix(level: str, name: str, cutoff: float) -> str:
    """Reuse the reference encoder and synchronize shared prefix cache writes."""
    import evaluate

    source = evaluate.media_path(Path(os.environ["SOCIALOMNI_MEDIA"]), level, name)
    directory = cache / "prefixes"
    directory.mkdir(parents=True, exist_ok=True)
    digest = evaluate.file_hash(source)
    with Lock(directory / f"{digest}.lock", timeout=600):
        path, _ = asyncio.run(evaluate.prefix(source, cutoff, directory, digest))
    # The reference encoder maps audio optionally. Reject silent mirrors
    # before a model can silently switch to video-only inference.
    audio = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        text=True,
    )
    if not audio.strip():
        raise ValueError(f"SocialOmni requires an audio track in {level}/{name}")
    return str(path)


async def score(item: str, answer: str) -> float:
    """Require all three official panel scores, including valid zero votes."""
    from judge_eval import SCORES, StreamingClient, prompt
    from rescore import PARAMETERS

    context = json.loads((runner / "judge-contexts.json").read_text())[item]
    judges = json.loads(await asyncio.to_thread(Path(os.environ["SOCIALOMNI_JUDGES"]).read_text))["judges"]
    standard = json.loads((runner / "judges.example.json").read_text())["judges"]
    # Only connection details may differ from the reference settings.
    settings = ("name", "model", "include_modalities", "enable_thinking", "reasoning_effort")
    if sorted(tuple(spec.get(k) for k in settings) for spec in judges) != sorted(tuple(spec.get(k) for k in settings) for spec in standard):
        raise ValueError("Use the standard SocialOmni judges.example.json panel")

    async def vote(spec: dict) -> int:
        client = StreamingClient(
            os.environ[spec["api_key_env"]],
            cache / "judges" / spec["name"],
            base_url=spec["base_url"],
            model=spec["model"],
            timeout=600,
            trust_env=True,
        )
        result = await client.complete(
            [{"role": "user", "content": prompt(context, answer)}],
            **PARAMETERS,
            require_text=True,
            include_modalities=spec.get("include_modalities", True),
            enable_thinking=spec.get("enable_thinking"),
            reasoning_effort=spec.get("reasoning_effort"),
        )
        value = result["text"].strip()
        if value not in SCORES:
            raise ValueError(f"Invalid score from {spec['name']} for {item}")
        return int(value)

    votes = await asyncio.gather(*(vote(spec) for spec in judges))
    return sum(votes) / len(votes)


if __name__ == "__main__":
    repo = Path(os.environ["SOCIALOMNI_REPO"]).resolve()
    runner = repo / "evaluation/hosted-omni"
    if not (runner / "evaluate.py").is_file():
        raise FileNotFoundError("Set SOCIALOMNI_REPO to a trusted checkout of MAC-AutoML/SocialOmni")
    sys.path.insert(0, str(runner))
    cache = Path(os.environ.get("SOCIALOMNI_CACHE", "~/.cache/lmms_eval/socialomni")).expanduser()
    action = sys.argv[1]
    args = json.load(sys.stdin)
    if action == "score":
        print(json.dumps(asyncio.run(score(**args))))
    else:
        print(json.dumps({"prefix": prefix, "rows": rows}[action](**args)))
