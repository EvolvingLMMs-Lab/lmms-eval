"""MM-UPD instruction tasks use the base TSV, and blank hints add no prompt line.

https://huggingface.co/datasets/MM-UPD/MM-UPD/blob/e4fa42387e422a01786b0991998c75a9cc355010/MM-UPD.py
"""

from pathlib import Path

import pytest
from datasets import load_dataset

from lmms_eval.tasks.mmupd import utils
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(utils.__file__).parent
DATA = "https://huggingface.co/datasets/MM-UPD/MM-UPD/resolve/e4fa42387e422a01786b0991998c75a9cc355010/data"


@pytest.mark.parametrize("family", ["mmaad", "mmiasd", "mmivqd"])
def test_mmupd_official_test_files(family):
    for variant in ("base", "option", "instruction"):
        task = f"{family}_{variant}"
        config = load_yaml_config(TASK_DIR / f"{task}.yaml")
        source = "base" if variant == "instruction" else variant
        assert config["dataset_path"] == "csv"
        assert config["test_split"] == "test"
        kwargs = config["dataset_kwargs"]
        assert kwargs["data_files"] == {"test": f"{DATA}/{family}_20240303_{source}.tsv"}
        assert kwargs["sep"] == "\t"
        assert kwargs.get("keep_default_na", True) is True
        # Sharing the base data must still select the instruction-specific scorer.
        assert config["metric_list"][0]["aggregation"].__name__ == task


def test_blank_hint_preserves_prompt_and_answer(tmp_path):
    config = load_yaml_config(TASK_DIR / "mmaad_base.yaml")
    path = tmp_path / "mmaad.tsv"
    path.write_text(
        """index\tquestion\thint\tA\tB\tC\tD\tE\tanswer\tmasked_answer\tcategory\tsource\tsplit\ttype
1\tWhich fruit?\t\tpear\tgrape\tplum\tapple\t\tD\t\tfood\tphoto\ttest\tstandard
""",
        encoding="utf-8",
    )
    kwargs = {**config["dataset_kwargs"], "data_files": {"test": str(path)}}
    doc = load_dataset("csv", **kwargs, split=config["test_split"])[0]
    # An empty string passes pd.notna and would prepend a newline to the question.
    assert config["doc_to_text"](doc, config["lmms_eval_specific_kwargs"]["default"]) == "Which fruit?\nA. pear\nB. grape\nC. plum\nD. apple\n"
    assert doc[config["doc_to_target"]] == "D"
    result = config["process_results"](doc, ["D"])["gpt_eval_score"]
    assert utils.mmupd_evaluator.prefetch_answer(result, "base") == result["answer"]
