import pytest

from lmms_eval.utils import Collator


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batch_never_mixes_tasks(batch_size):
    """Two tasks with equal generation settings must not share a batch."""
    gen_kwargs = {"max_new_tokens": 16, "until": []}
    requests = [(f"question {doc_id}", dict(gen_kwargs), None, doc_id, task, "test") for task in ("task_a", "task_b") for doc_id in range(3)]
    collator = Collator(requests, lambda x: x[0], grouping=True)

    chunks = [list(chunk) for chunk in collator.get_batched(n=batch_size)]

    assert all(len({(task, split) for *_, task, split in chunk}) == 1 for chunk in chunks)
    assert collator.get_original([request for chunk in chunks for request in chunk]) == requests
