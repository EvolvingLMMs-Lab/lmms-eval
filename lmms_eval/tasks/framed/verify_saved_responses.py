"""Offline replay through the actual task functions; never constructs a model."""

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRIC_COLUMNS = {
    "framed_t1_f1": "T1_q1_f1",
    "framed_td": "TD_valid",
    "framed_miss_flip": "miss_flip_rate",
    "framed_caption_blame": "T2_caption_blame_rate",
    "framed_label_flip_accuracy": "label_flip_accuracy",
    "framed_flip_accuracy": "flip_accuracy",
}
AGGREGATORS = {
    "framed_t1_f1": "aggregate_t1_f1",
    "framed_td": "aggregate_td",
    "framed_miss_flip": "aggregate_miss_flip",
    "framed_caption_blame": "aggregate_caption_blame",
    "framed_label_flip_accuracy": "aggregate_label_flip_accuracy",
    "framed_flip_accuracy": "aggregate_flip_accuracy",
}


def load_utils():
    spec = importlib.util.spec_from_file_location("framed_replay_utils", HERE / "utils.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the FRAMED task utils")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(root: Path, tolerance_points: float = 0.1) -> dict:
    """Compare raw-output replay with the frozen scorer, including prompt hashes."""
    import pyarrow.parquet as pq

    root = root.resolve()
    utils = load_utils()
    with (root / "eval/results/scores/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["shots"] == "0" and row["aggregate"].lower() == "false"]
    assert len(rows) == 10
    original_parser = ast.parse((root / "eval/common/parse.py").read_text(encoding="utf-8"))
    bundled_parser = ast.parse((HERE / "_parser.py").read_text(encoding="utf-8"))
    # Ruff splits combined import statements; normalize that formatting change.
    for tree in (original_parser, bundled_parser):
        tree.body = [part for node in tree.body for part in ([ast.Import(names=[alias]) for alias in node.names] if isinstance(node, ast.Import) else [node])]
    assert ast.dump(original_parser) == ast.dump(bundled_parser), "Bundled parser semantics changed"
    for filename in ["system_prompt.txt", "user_template.txt"]:
        assert (HERE / filename).read_bytes() == (root / "eval/prompts" / filename).read_bytes(), "Canonical prompt changed"
    documents = {}
    columns = ["item_id", "id", "source_uid", "test", "caption", "gold_is_propaganda", "gold_technique_id", "gold_evidence_sources", "pair_key"]
    for path in sorted((root / "hf_release/FRAMED/data/eval").glob("test-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=columns):
            for doc in batch.to_pylist():
                key = (doc["test"], doc["source_uid"])
                assert key not in documents
                documents[key] = doc
    assert len(documents) == 3964
    comparison = []
    prompt_checks = 0
    inputs = {}
    for reference in rows:
        model = reference["model"]
        values = {metric: [] for metric in METRIC_COLUMNS}
        seen = set()
        for test in ["T1", "T2", "C1", "C2", "C3"]:
            path = root / "eval/results" / model / test / "shots0.jsonl"
            inputs[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                logged = json.loads(line)
                key = (test, logged["uid"])
                assert key not in seen
                seen.add(key)
                doc = documents[key]
                assert utils.prompt_sha256(doc) == logged["prompt_sha256"], f"Prompt mismatch: {model}/{test}/{logged['uid']}"
                prompt_checks += 1
                raw = logged.get("raw_output_retry")
                if raw is None:
                    raw = logged.get("raw_output")
                processed = utils.process_results(doc, [raw])
                for metric in METRIC_COLUMNS:
                    values[metric].append(processed[metric])
        assert seen == set(documents)
        result = {"model": model, "metrics": {}}
        for metric, column in METRIC_COLUMNS.items():
            actual = getattr(utils, AGGREGATORS[metric])(values[metric])
            expected = 100.0 * float(reference[column])
            delta = abs(actual - expected)
            assert math.isfinite(actual) and delta <= tolerance_points, f"{model}/{metric}: {delta} points"
            result["metrics"][metric] = dict(adapter=actual, reference=expected, delta_points=delta)
        comparison.append(result)
        print("VERIFIED", model, "max_delta_points", max(row["delta_points"] for row in result["metrics"].values()), flush=True)
    return dict(
        status="PASS",
        models=len(comparison),
        responses=prompt_checks,
        prompt_hashes_verified=prompt_checks,
        parser_ast_identical=True,
        prompt_files_byte_identical=True,
        tolerance_points=tolerance_points,
        live_inference="NOT RUN: explicitly prohibited by the user",
        comparison=comparison,
        input_sha256=inputs,
    )


def render_table(report: dict) -> str:
    """Show adapter/reference values together, in paper percentage units."""
    lines = ["| Model | T1 F1 | TD valid | Miss-flip | Caption blame | Label-flip | Flip | Max delta (pp) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["comparison"]:
        values = [f"{row['metrics'][metric]['adapter']:.1f} / {row['metrics'][metric]['reference']:.1f}" for metric in METRIC_COLUMNS]
        delta = max(result["delta_points"] for result in row["metrics"].values())
        lines.append("| " + row["model"] + " | " + " | ".join(values) + f" | {delta:.6f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True, help="Local PropagandaBench checkout; no Hub access is used")
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--report-markdown", type=Path)
    args = parser.parse_args()
    report = verify(args.benchmark_root)
    table = render_table(report)
    print(table)
    if args.report_json:
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.report_markdown:
        preface = "# FRAMED saved-response verification\n\nAll cells are adapter / original scorer (%; TD in percentage points).\n\n"
        conclusion = "\n39,640 raw saved responses and their initial prompt hashes were checked. Parser AST and canonical prompt files match the benchmark. Live-model E2E: NOT RUN, as instructed.\n"
        args.report_markdown.write_text(preface + table + conclusion, encoding="utf-8")


if __name__ == "__main__":
    main()
