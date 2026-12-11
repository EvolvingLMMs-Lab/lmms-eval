import datasets
import pytest

from lmms_eval.api.filter import Filter, FilterEnsemble
from lmms_eval.api.instance import Instance
from lmms_eval.api.task import ConfigurableTask


class RecordDocs(Filter):
    def apply(self, resps, docs):
        self.docs = docs
        return [[doc["id"]] for _, doc in zip(resps, docs)]


def run_filters(docs, doc_ids):
    task = ConfigurableTask.__new__(ConfigurableTask)
    task.task_docs = docs
    task._instances = [Instance(request_type="generate_until", arguments=("",), idx=0, metadata={"task": "t", "doc_id": doc_id, "repeats": 1}) for doc_id in doc_ids]
    record = RecordDocs()
    task._filters = [FilterEnsemble(name="record", filters=[record])]
    task.apply_filters()
    return record.docs, [inst.filtered_resps["record"] for inst in task._instances]


ROWS = [{"id": f"doc{i}"} for i in range(4)]


@pytest.mark.parametrize("make_docs", [datasets.Dataset.from_list, list], ids=["dataset", "list"])
@pytest.mark.parametrize("doc_ids", [[1, 2], [1, 3], [0, 0, 1, 1, 2, 2, 3, 3]], ids=["offset", "rank_shard", "choices"])
def test_filters_get_the_doc_of_each_instance(make_docs, doc_ids):
    _, filtered = run_filters(make_docs(ROWS), doc_ids)

    assert filtered == [[f"doc{i}"] for i in doc_ids]


def test_filters_get_task_docs_unchanged_when_instances_match_docs():
    docs = datasets.Dataset.from_list(ROWS)

    seen, _ = run_filters(docs, [0, 1, 2, 3])

    assert seen is docs


def test_filters_can_use_column_access_and_features_on_selected_docs():
    class ColumnFilter(Filter):
        def apply(self, resps, docs):
            self.ids = docs["id"]
            self.features = list(docs.features)
            return [[doc_id] for doc_id in self.ids]

    task = ConfigurableTask.__new__(ConfigurableTask)
    task.task_docs = datasets.Dataset.from_list(ROWS)
    task._instances = [Instance(request_type="generate_until", arguments=("",), idx=0, metadata={"task": "t", "doc_id": doc_id, "repeats": 1}) for doc_id in (2, 3)]
    column_filter = ColumnFilter()
    task._filters = [FilterEnsemble(name="column", filters=[column_filter])]
    task.apply_filters()

    assert list(column_filter.ids) == ["doc2", "doc3"]
    assert column_filter.features == ["id"]
    assert [inst.filtered_resps["column"] for inst in task._instances] == [["doc2"], ["doc3"]]


@pytest.mark.parametrize("make_docs", [datasets.Dataset.from_list, list], ids=["dataset", "list"])
def test_filters_run_with_no_instances(make_docs):
    docs, filtered = run_filters(make_docs(ROWS), [])

    assert len(docs) == 0
    assert filtered == []
