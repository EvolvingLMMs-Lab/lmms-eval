"""Regression tests for issue #1319.

Text-only tasks (``doc_to_visual is None``) that fall back on the auto
``doc_to_messages`` wrapper must carry the full task context (description +
few-shot examples + current question) in the user turn, matching the ``ctx``
built by ``build_all_requests`` and the simple adapters (lm-eval-harness
semantics). Multimodal tasks and tasks with an explicit ``doc_to_messages``
must be unchanged.

The tasks here are constructed from in-memory datasets (``datasets.load_dataset``
is monkeypatched), so no download or network access is needed.
"""

import datasets
import pytest

import lmms_eval.api.metrics  # noqa: F401  # registers metric/aggregation fns (evaluator does this in real runs)
from lmms_eval.api.task import ConfigurableMessagesTask, ConfigurableTask

TRAIN_DOCS = [
    {"subject": "math", "question": "1+1=?", "answer": "2"},
    {"subject": "math", "question": "2+2=?", "answer": "4"},
    {"subject": "math", "question": "3+3=?", "answer": "6"},
]
TEST_DOCS = [
    {"subject": "math", "question": "What is 2+2?", "answer": "4"},
]

DESCRIPTION = "The following are multiple choice questions (with answers) about math."


def _text_only_config():
    return {
        "task": "demo_text_ctx",
        "dataset_path": "lmms-lab/demo",
        "dataset_name": "default",
        "test_split": "test",
        "training_split": "train",
        "fewshot_split": "train",
        "doc_to_text": lambda doc: f"Question: {doc['question']}",
        "doc_to_target": lambda doc: doc["answer"],
        "doc_to_visual": None,
        "doc_to_messages": None,
        "description": DESCRIPTION,
        "num_fewshot": 2,
        "fewshot_config": {"sampler": "first_n"},
        "output_type": "generate_until",
    }


def _build_task(monkeypatch, tmp_path, config, task_class=ConfigurableMessagesTask):
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path))
    dataset = datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_list(TRAIN_DOCS),
            "test": datasets.Dataset.from_list(TEST_DOCS),
        }
    )
    monkeypatch.setattr(
        "lmms_eval.api.task.datasets.load_dataset",
        lambda *args, **kwargs: dataset,
    )
    return task_class(config=config)


def _user_text(messages):
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    texts = [p["text"] for p in messages[0]["content"] if isinstance(p, dict) and p.get("type") == "text"]
    assert len(texts) == 1
    return texts[0]


@pytest.fixture
def text_task(monkeypatch, tmp_path):
    return _build_task(monkeypatch, tmp_path, _text_only_config())


def test_text_task_auto_messages_equal_fewshot_context(text_task):
    doc = TEST_DOCS[0]
    user_text = _user_text(text_task.doc_to_messages(doc))
    expected = text_task.fewshot_context(doc, text_task.config.num_fewshot)
    assert user_text == expected


def test_text_task_auto_messages_contain_description_fewshot_and_question(text_task):
    doc = TEST_DOCS[0]
    user_text = _user_text(text_task.doc_to_messages(doc))
    assert DESCRIPTION in user_text
    assert "Question: 1+1=?" in user_text
    assert "Question: 2+2=?" in user_text
    assert "Question: What is 2+2?" in user_text


def test_text_task_auto_messages_are_deterministic(text_task):
    doc = TEST_DOCS[0]
    assert text_task.doc_to_messages(doc) == text_task.doc_to_messages(doc)


def test_text_task_auto_messages_num_fewshot_zero_keeps_description(monkeypatch, tmp_path):
    config = _text_only_config()
    config["num_fewshot"] = 0
    task = _build_task(monkeypatch, tmp_path, config)
    doc = TEST_DOCS[0]
    user_text = _user_text(task.doc_to_messages(doc))
    assert user_text == task.fewshot_context(doc, 0)
    assert DESCRIPTION in user_text
    assert "Question: What is 2+2?" in user_text


def test_multimodal_auto_messages_unchanged(monkeypatch, tmp_path):
    config = _text_only_config()
    config["doc_to_visual"] = lambda doc: ["image1.png"]
    task = _build_task(monkeypatch, tmp_path, config)
    doc = TEST_DOCS[0]

    messages = task.doc_to_messages(doc)
    assert len(messages) == 1 and messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert content[0] == {"type": "image", "url": "image1.png"}
    user_text = _user_text(messages)
    assert user_text == task.doc_to_text(doc)
    assert "Question: What is 2+2?" in user_text
    assert DESCRIPTION not in user_text


def test_explicit_doc_to_messages_unchanged(monkeypatch, tmp_path):
    def explicit_doc_to_messages(doc):
        return [{"role": "user", "content": [{"type": "text", "text": f"Q only: {doc['question']}"}]}]

    config = _text_only_config()
    config["doc_to_messages"] = explicit_doc_to_messages
    task = _build_task(monkeypatch, tmp_path, config)
    doc = TEST_DOCS[0]

    messages = task.doc_to_messages(doc)
    assert messages == [{"role": "user", "content": [{"type": "text", "text": "Q only: What is 2+2?"}]}]


@pytest.mark.parametrize("task_class", [ConfigurableTask, ConfigurableMessagesTask])
def test_num_fewshot_without_fewshot_config_builds_default_sampler(monkeypatch, tmp_path, task_class):
    # gsm8k sets num_fewshot: 5 with no fewshot_config, and --num_fewshot does the same for any task.
    config = _text_only_config()
    del config["fewshot_config"]
    task = _build_task(monkeypatch, tmp_path, config, task_class)
    task.set_fewshot_seed(1234)
    task.build_all_requests(limit=1)

    ctx = task.instances[0].args[0]
    assert ctx.startswith(DESCRIPTION)
    assert ctx.endswith("Question: What is 2+2?")
    assert sum(f"Question: {doc['question']}" in ctx for doc in TRAIN_DOCS) == 2


def test_system_instruction_with_description_and_no_sampler(monkeypatch, tmp_path):
    config = _text_only_config()
    del config["fewshot_config"]
    config["num_fewshot"] = 0
    task = _build_task(monkeypatch, tmp_path, config, ConfigurableTask)
    ctx = task.fewshot_context(TEST_DOCS[0], 0, system_instruction="Be brief.")
    assert ctx.startswith(f"Be brief.\n\n{DESCRIPTION}")
    assert ctx.endswith("Question: What is 2+2?")


@pytest.mark.parametrize("task_class", [ConfigurableTask, ConfigurableMessagesTask])
def test_default_sampler_without_fewshot_config_matches_explicit_default(monkeypatch, tmp_path, task_class):
    # Same seed, same split: the sampler built on demand must pick the demonstrations an explicit
    # fewshot_config {"sampler": "default"} picks, for every document.
    contexts = []
    for fewshot_config in (None, {"sampler": "default"}):
        config = _text_only_config()
        config["num_fewshot"] = 1
        if fewshot_config is None:
            del config["fewshot_config"]
        else:
            config["fewshot_config"] = fewshot_config
        task = _build_task(monkeypatch, tmp_path, config, task_class)
        task.set_fewshot_seed(4321)
        task.build_all_requests(limit=1)
        contexts.append(task.instances[0].args[0])
    assert contexts[0] == contexts[1]


@pytest.mark.parametrize("task_class", [ConfigurableTask, ConfigurableMessagesTask])
def test_fewshot_context_uses_the_samples_in_the_config(monkeypatch, tmp_path, task_class):
    """gsm8k_cot has only a test split and writes its demonstrations in ``fewshot_config``."""
    config = _text_only_config()
    del config["training_split"], config["fewshot_split"], config["description"]
    config["doc_to_target"] = lambda doc: doc.get("answer", doc.get("target"))
    config["fewshot_config"] = {
        "sampler": "first_n",
        "samples": [
            {"question": "What is 5+4?", "target": "5 + 4 = 9. The answer is 9."},
            {"question": "What is 9-1?", "target": "9 - 1 = 8. The answer is 8."},
        ],
    }
    task = _build_task(monkeypatch, tmp_path, config, task_class=task_class)

    context = task.fewshot_context(TEST_DOCS[0], 2)

    assert context == "Question: What is 5+4? 5 + 4 = 9. The answer is 9.\n\nQuestion: What is 9-1? 9 - 1 = 8. The answer is 8.\n\nQuestion: What is 2+2?"


@pytest.mark.parametrize("rank", [0, 1])
def test_auto_fewshot_reuses_prepared_context(monkeypatch, tmp_path, rank: int) -> None:
    monkeypatch.setattr("lmms_eval.caching.cache.PATH", str(tmp_path / "requests"))
    prompts = []
    for refresh in (False, False, True):
        task = _build_task(monkeypatch, tmp_path, dict(_text_only_config(), fewshot_config=None))
        task.set_fewshot_seed(1234)
        task.build_all_requests(limit=1, rank=rank, world_size=2, cache_requests=True, rewrite_requests_cache=refresh, system_instruction="RED")
        (request,) = task.instances
        assert bool(request.metadata.get("__padding_only__")) == bool(rank)
        context, messages = request.args[:2]
        assert context.startswith(f"RED\n\n{DESCRIPTION}")
        state = task.sampler.rnd.getstate()
        assert _user_text(messages(TEST_DOCS[0])) == context
        assert _user_text(messages(TEST_DOCS[0])) == context
        assert task.sampler.rnd.getstate() == state
        prompts.append(context)
    assert prompts[0] == prompts[1] == prompts[2]


@pytest.mark.parametrize("shots", [0, 2])
def test_visual_question_uses_full_document(monkeypatch, tmp_path, shots: int) -> None:
    def question(doc: dict) -> str:
        marker = "<image>" if doc.get("question_images") else ""
        return f"left {marker} right"

    task = _build_task(monkeypatch, tmp_path, dict(_text_only_config(), num_fewshot=shots, doc_to_text=question, doc_to_visual=lambda doc: doc["question_images"]))
    task.build_all_requests(system_instruction="RED" if shots else None)
    messages = task.instances[0].args[1]
    assert messages({**TEST_DOCS[0], "question_images": ["photo.png"]}) == [{"role": "user", "content": [{"type": "text", "text": "left"}, {"type": "image", "url": "photo.png"}, {"type": "text", "text": "right"}]}]


@pytest.mark.parametrize(
    "split,column,feature",
    [
        ("test", "payload", datasets.Sequence(datasets.Image())),
        ("train", "payload", datasets.Audio()),
        ("test", "payload", {"nested": datasets.Image()}),
        ("test", "video_path", datasets.Value("string")),
    ],
)
def test_media_columns_keep_live_callback(monkeypatch, tmp_path, split: str, column: str, feature: object) -> None:
    task = _build_task(monkeypatch, tmp_path, _text_only_config())
    data = task.dataset[split]
    task.dataset[split] = data.add_column(column, [None] * len(data)).cast_column(column, feature)
    task.build_all_requests(system_instruction="RED")
    assert task.instances[0].args[1] == task.doc_to_messages


def test_batch_uses_each_prepared_context(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lmms_eval.models.chat.huggingface import Huggingface

    task = _build_task(monkeypatch, tmp_path, _text_only_config())
    task.dataset["test"] = task.dataset_no_image["test"] = datasets.Dataset.from_list(TRAIN_DOCS)
    task.build_all_requests(system_instruction="RED")
    processor = Mock(side_effect=StopIteration)
    model = SimpleNamespace(batch_size=2, rank=0, processor=processor, system_prompt=None, task_dict={task.task_name: task.dataset})
    batch = task.instances[:2]
    with pytest.raises(StopIteration):
        Huggingface.generate_until(model, batch)
    assert [call.args[0][0]["content"][0]["text"] for call in processor.apply_chat_template.call_args_list] == [request.args[0] for request in batch]


@pytest.mark.parametrize("task_class", [ConfigurableTask, ConfigurableMessagesTask])
def test_fewshot_examples_use_the_text_and_target_of_fewshot_config(monkeypatch, tmp_path, task_class):
    """mmlu_pro shows worked solutions, so its demonstrations are not rendered like the question."""

    def worked_example(doc):
        return f"Question: {doc['question']}\nAnswer: Let me add. The answer is {doc['answer']}.\n\n"

    config = _text_only_config()
    del config["description"]
    config["fewshot_config"] = {"sampler": "first_n", "doc_to_text": worked_example, "doc_to_target": ""}
    task = _build_task(monkeypatch, tmp_path, config, task_class=task_class)

    context = task.fewshot_context(TEST_DOCS[0], 2)

    assert context == "Question: 1+1=?\nAnswer: Let me add. The answer is 2.\n\nQuestion: 2+2=?\nAnswer: Let me add. The answer is 4.\n\nQuestion: What is 2+2?"

    config["fewshot_config"] = {"sampler": "first_n", "doc_to_target": lambda doc: f"It is {doc['answer']}."}
    task = _build_task(monkeypatch, tmp_path, config, task_class=task_class)

    assert task.fewshot_context(TEST_DOCS[0], 1) == "Question: 1+1=? It is 2.\n\nQuestion: What is 2+2?"
