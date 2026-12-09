from importlib import import_module

import nltk
import pytest

LANGUAGE_AND_WORD_COUNT_DOC = {
    "key": 1,
    "prompt": "Describe a park in English using at least ten words.",
    "instruction_id_list": ["language:response_language", "length_constraints:number_words"],
    "kwargs": [{"language": "en"}, {"num_words": 10, "relation": "at least"}],
}
PARK_RESPONSE = "Children play under the trees while their parents read books and enjoy the warm afternoon sunshine."


@pytest.fixture(autouse=True)
def skip_punkt_download(monkeypatch):
    # IFEval attempts this download on import. These rows don't use sentence tokenization.
    monkeypatch.setattr(nltk, "download", lambda resource: None)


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
