from importlib import import_module

import pytest

LANGUAGE_AND_WORD_COUNT_DOC = {
    "key": 1,
    "prompt": "Describe a park in English using at least ten words.",
    "instruction_id_list": ["language:response_language", "length_constraints:number_words"],
    "kwargs": [{"language": "en"}, {"num_words": 10, "relation": "at least"}],
}
PARK_RESPONSE = "Children play under the trees while their parents read books and enjoy the warm afternoon sunshine."


@pytest.fixture(autouse=True)
def configure_voicebench_judge(monkeypatch):
    # VoiceBench creates its judge at import time. The IFEval scorer never calls it.
    monkeypatch.setenv("API_TYPE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


@pytest.fixture(
    params=[
        pytest.param(
            ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, "Dr. Rivera arrived. She brought coffee.", "Dr. Rivera arrived."),
            id="sentence_count",
        ),
        pytest.param(
            ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "Use NASA and ESA references.", "Use NASA-ESA references."),
            id="capital_word_frequency",
        ),
    ]
)
def tokenizer_case(request):
    instruction_id, kwargs, passing_response, failing_response = request.param
    doc = {"key": 3, "prompt": "Follow the instruction.", "instruction_id_list": [instruction_id], "kwargs": [kwargs]}
    return doc, passing_response, failing_response


def test_ifeval_scores_language_and_word_count():
    from lmms_eval.tasks.ifeval import utils

    assert utils.process_results(LANGUAGE_AND_WORD_COUNT_DOC, [PARK_RESPONSE]) == {
        "prompt_level_strict_acc": True,
        "inst_level_strict_acc": [True, True],
        "prompt_level_loose_acc": True,
        "inst_level_loose_acc": [True, True],
    }


def test_voicebench_ifeval_scores_language_and_word_count():
    from lmms_eval.tasks.voicebench import utils

    # Surface missing dependencies directly. The scoring callback catches import failures.
    import_module("lmms_eval.tasks.voicebench.instruction_following_eval.instructions_registry")
    assert utils.voicebench_process_results_ifeval(LANGUAGE_AND_WORD_COUNT_DOC, [PARK_RESPONSE]) == {"accuracy": 1.0}


def test_ifeval_scores_tokenizer_instructions(tokenizer_case):
    from lmms_eval.tasks.ifeval import utils

    doc, passing_response, failing_response = tokenizer_case
    for response, expected in ((passing_response, True), (failing_response, False)):
        assert utils.process_results(doc, [response]) == {
            "prompt_level_strict_acc": expected,
            "inst_level_strict_acc": [expected],
            "prompt_level_loose_acc": expected,
            "inst_level_loose_acc": [expected],
        }


def test_voicebench_ifeval_scores_tokenizer_instructions(tokenizer_case):
    from lmms_eval.tasks.voicebench import utils

    doc, passing_response, failing_response = tokenizer_case
    assert utils.voicebench_process_results_ifeval(doc, [passing_response]) == {"accuracy": 1.0}
    assert utils.voicebench_process_results_ifeval(doc, [failing_response]) == {"accuracy": 0.0}


def test_punctuation_only_scores():
    from lmms_eval.tasks.ifeval import utils as ifeval
    from lmms_eval.tasks.voicebench import utils as voicebench

    doc = {
        "key": 2,
        "prompt": "Name a fruit without using commas.",
        "instruction_id_list": ["punctuation:no_comma"],
        "kwargs": [{}],
    }
    assert ifeval.process_results(doc, ["An apple."]) == {
        "prompt_level_strict_acc": True,
        "inst_level_strict_acc": [True],
        "prompt_level_loose_acc": True,
        "inst_level_loose_acc": [True],
    }
    assert voicebench.voicebench_process_results_ifeval(doc, ["An apple."]) == {"accuracy": 1.0}


def test_ensure_punkt_data_explains_failed_download(monkeypatch):
    import nltk

    from lmms_eval.tasks._task_utils import nltk_utils

    def missing(resource):
        raise LookupError(resource)

    def refuse(package, **kwargs):
        raise ValueError("Error loading: no network")

    monkeypatch.setattr(nltk.data, "find", missing)
    monkeypatch.setattr(nltk, "download", refuse)
    with pytest.raises(LookupError, match=r"could not be downloaded.*no network.*nltk\.downloader punkt"):
        nltk_utils.ensure_punkt_data()
