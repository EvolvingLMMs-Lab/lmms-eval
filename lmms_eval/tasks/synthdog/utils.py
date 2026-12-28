import json

from lmms_eval.tasks.synthdog.donut_evaluator import JSONParseEvaluator

evaluator = JSONParseEvaluator()


def synthdog_doc_to_visual(doc):
    # Assuming the 'doc' dictionary has a key 'image' with image data
    return [doc["image"].convert("RGB")]


def synthdog_doc_to_target(doc):
    # Assuming the 'doc' dictionary has a key 'image' with image data
    return [json.loads(doc["ground_truth"])["gt_parse"]["text_sequence"]]


def synthdog_process_results(doc, results):
    pred = {"text_sequence": results[0].strip()}
    gt_ans = json.loads(doc["ground_truth"])["gt_parse"]

    predictions = []
    ground_truths = []
    accs = []

    score = evaluator.cal_acc(pred, gt_ans)

    accs.append(score)

    predictions.append(pred)
    ground_truths.append(gt_ans)

    return {
        "tree_edit_distance": {"score": score, "prediction": pred, "ground_truth": gt_ans},
    }


def synthdog_aggregate_ted(results, args):
    return sum(result["score"] for result in results) / len(results)
