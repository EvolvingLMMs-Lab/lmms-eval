from importlib.metadata import requires

import pytest
from packaging.requirements import Requirement


def test_anls_is_a_base_dependency() -> None:
    requirements = map(Requirement, requires("lmms-eval") or [])
    assert any(requirement.name == "anls" and requirement.marker is None for requirement in requirements)


def test_chartqapro_loads_and_scores_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    from lmms_eval.tasks import TaskManager

    doc = {"Question": "What is shown?", "Answer": ["orchard"], "Question Type": "Factoid", "Year": ["NO"]}
    dataset = datasets.DatasetDict(test=datasets.Dataset.from_list([doc]))
    monkeypatch.setattr(datasets, "load_dataset", lambda **kwargs: dataset)

    task = TaskManager().load_task_or_group("chartqapro")["chartqapro"]

    assert task.process_results(doc, ["orchad"]) == pytest.approx({"relaxed_overall": 6 / 7, "relaxed_factoid": 6 / 7})


def test_conbench_loads_and_scores_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    from lmms_eval.tasks import TaskManager

    doc = {"question": "What is shown?", "answer": "international space station", "question_field": "Q/A", "image_id": 1}
    dataset = datasets.DatasetDict(test=datasets.Dataset.from_list([doc]))
    monkeypatch.setattr(datasets, "load_dataset", lambda **kwargs: dataset)

    manager = TaskManager()
    assert manager.match_tasks(["conbench", "ConBench"]) == ["ConBench", "conbench"]
    for name in ("conbench", "ConBench"):
        task = manager.load_task_or_group(name)["ConBench"]
        assert task.process_results(doc, ["internationl space station"]) == {"ConScore_D": {"image_id": 1, "question_field": "Q/A", "score": 1}}
