"""LiveXiv asks for the option's letter. A reply that states it in another common form must count too."""

import pytest

from lmms_eval.tasks.livexiv_tqa import utils as tqa
from lmms_eval.tasks.livexiv_vqa import utils as vqa

TASKS = [(tqa, "livexiv_tqa"), (vqa, "livexiv_vqa")]


@pytest.mark.parametrize("task, metric", TASKS)
@pytest.mark.parametrize(
    "reply, expected",
    [
        ("C", 1.0),
        ("C. 0.56", 1.0),
        ("(C) 0.56", 1.0),
        ("**C**", 1.0),
        ("Answer: C", 1.0),
        ("The correct option is C.", 1.0),
        ("Answer: The correct option is C", 1.0),
        ("To find the difference, subtract them. The answer is C.", 1.0),
        ("B", 0.0),
        ("Comparing the rows, the answer is B.", 0.0),
        ("Cannot be determined from the table.", 0.0),
        ("", 0.0),
    ],
)
def test_reply_is_scored_by_the_option_it_states(task, metric, reply, expected):
    result = task.livexiv_process_result({"gt": "C"}, [reply])

    assert task.livexiv_aggregation_result([result[metric]]) == expected
