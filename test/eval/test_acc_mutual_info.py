"""``acc_mutual_info`` for multiple_choice tasks.

The metric adds one unconditional request per choice and picks the choice with
the highest pointwise mutual information, log P(choice|ctx) - log P(choice).
Loglikelihood backends return the negative log-likelihood of the continuation
(the multiple_choice branch takes the argmin of it), and they unpack the
six-field likelihood layout (ctx, continuation, visual, doc_id, task, split).
"""

import math

import PIL.Image
import pytest

import lmms_eval.api.metrics  # noqa: F401 - registers the built-in metrics
from lmms_eval.api.registry import METRIC_REGISTRY
from lmms_eval.api.task import ConfigurableMessagesTask, ConfigurableTask, TaskConfig
from test.models.test_llava_onevision_loglikelihood import _make_model as _make_llava_onevision
from test.models.test_llava_onevision_loglikelihood import processed_visuals  # noqa: F401 - pytest fixture

METADATA = {"task": "pmi-contract", "doc_id": 0, "split": "test", "repeats": 1}
CONTEXT = "Question: which word follows?\nAnswer:"
IMAGE = PIL.Image.new("RGB", (5, 7))


def _task(task_class=ConfigurableTask):
    task = object.__new__(task_class)
    task.OUTPUT_TYPE = "multiple_choice"
    task._config = TaskConfig(
        task="pmi-contract",
        output_type="multiple_choice",
        doc_to_text="question",
        doc_to_target="answer",
        doc_to_choice=["common", "rare", "odd"],
        doc_to_visual=lambda doc: [IMAGE],
    )
    task.lmms_eval_specific_kwargs = None
    task.model_specific_target_kwargs = None
    task.multiple_input = False
    task.multiple_target = False
    task._metric_fn_list = {name: METRIC_REGISTRY[name] for name in ("acc", "acc_mutual_info")}
    task.dataset = {"test": [{"question": "which word follows?", "answer": 1}]}
    task.features = {"question": None, "answer": None}
    return task


@pytest.mark.parametrize("task_class", [ConfigurableTask, ConfigurableMessagesTask])
def test_unconditional_requests_use_the_six_field_likelihood_layout(task_class):
    task = _task(task_class)

    requests = task.construct_requests(0, CONTEXT, metadata=METADATA)

    assert len(requests) == 6
    doc = task.dataset["test"][0]
    for request in requests:
        # The unpacking every six-field backend performs (llava, llava_onevision, qwen_vl, ...).
        context, continuation, doc_to_visual, doc_id, task_name, split = request.args
        assert (doc_id, task_name, split) == (0, "pmi-contract", "test")
        assert isinstance(continuation, str)
    conditional, unconditional = requests[:3], requests[3:]
    assert [request.args[0] for request in conditional] == [CONTEXT] * 3
    assert [request.args[0] for request in unconditional] == [""] * 3
    assert [request.args[1] for request in unconditional] == ["common", "rare", "odd"]
    assert [request.idx for request in unconditional] == [0, 1, 2]
    # The unconditional prior is the choice on its own: no context and no media.
    assert all(request.args[2](doc) == [] for request in unconditional)
    assert all(request.args[2](doc) == [IMAGE] for request in conditional)


def test_acc_mutual_info_picks_the_choice_with_the_highest_pmi():
    task = _task()
    doc = task.dataset["test"][0]
    # Negative log-likelihoods. "common" is the most likely continuation (acc picks it),
    # but it is just as likely without the context; the context raises "rare" the most.
    conditional = [1.0, 2.0, 6.0]
    unconditional = [1.0, 7.0, 3.0]  # PMI = nll_u - nll_c = [0, 5, -3]
    results = []
    for nll_c, nll_u in zip(conditional, unconditional):
        # The evaluator sorts a document's instances by idx, which interleaves them.
        results += [(nll_c, False), (nll_u, False)]

    scores = task.process_results(doc, results)

    assert scores["acc"] == 0.0  # gold is "rare"; the plain argmin picks "common"
    assert scores["acc_mutual_info"] == 1.0


def test_acc_mutual_info_is_wrong_when_the_context_lowers_the_gold_choice():
    task = _task()
    doc = task.dataset["test"][0]
    conditional = [2.0, 5.0, 4.0]
    unconditional = [6.0, 3.0, 4.0]  # PMI = [4, -2, 0]: the context makes "rare" less likely

    results = [pair for nll_c, nll_u in zip(conditional, unconditional) for pair in ((nll_c, False), (nll_u, False))]

    assert task.process_results(doc, results)["acc_mutual_info"] == 0.0


def test_acc_mutual_info_end_to_end_ordering_matches_construct_requests():
    """Score requests in the order construct_requests builds them, after the evaluator's idx sort."""
    task = _task()
    doc = task.dataset["test"][0]
    requests = task.construct_requests(0, CONTEXT, metadata=METADATA)
    nll = {(CONTEXT, " common"): 1.0, (CONTEXT, " rare"): 2.0, (CONTEXT, " odd"): 6.0, ("", "common"): 1.0, ("", "rare"): 7.0, ("", "odd"): 3.0}
    for request in requests:
        request.resps = [(nll[request.args[0], request.args[1]], False)]
    ordered = sorted(requests, key=lambda request: request.idx)

    scores = task.process_results(doc, [request.resps[0] for request in ordered])

    assert scores == {"acc": 0.0, "acc_mutual_info": 1.0}


def test_unconditional_visual_callback_is_importable_for_caching():
    task = _task()
    requests = task.construct_requests(0, CONTEXT, metadata=METADATA)
    callback = requests[-1].args[2]
    assert callback.__module__ == "lmms_eval.api.task"
    assert "<lambda>" not in callback.__qualname__


def test_llava_onevision_scores_the_unconditional_requests(processed_visuals):  # noqa: F811 - the imported fixture
    """A six-field backend scores every request acc_mutual_info builds, the unconditional ones without media."""
    task = _task()
    doc = task.dataset["test"][0]
    model = _make_llava_onevision({"pmi-contract": {"test": [doc]}})
    requests = task.construct_requests(0, CONTEXT, metadata=METADATA)

    scores = model.loglikelihood(requests)

    assert len(scores) == 6
    assert all(math.isfinite(loss) for loss, _ in scores)
    assert processed_visuals == [[IMAGE]] * 3  # the three conditional requests only
    assert [call["images"] is None for call in model._model.calls] == [False] * 3 + [True] * 3
