import json
import unittest

from lmms_eval.tasks import TaskManager
from lmms_eval.tasks.omr_batch_grading import utils


class TestOMRBatchGrading(unittest.TestCase):
    def setUp(self):
        self.records = {"123456": {"points": [4, -2], "rank": 1}, "456789": {"points": [0, -1], "rank": 2}}
        self.doc = {"record_hashes": [utils.record_hash(key, value) for key, value in self.records.items()]}

    def test_fixture_and_chat(self):
        name = "omr_batch_grading"
        task = TaskManager().load_task_or_group([name], task_type="chat")[name]
        self.assertEqual(len(task.test_docs()), 1)
        doc = task.test_docs()[0]
        self.assertEqual(len(set(doc["record_hashes"])), 6)
        self.assertEqual(set(json.loads(task.doc_to_target(doc))), set(doc["record_hashes"]))
        messages = task.doc_to_messages(doc)
        self.assertEqual(len(messages), 1)
        text, visual = messages[0]["content"]
        self.assertEqual(text["text"], task.doc_to_text(doc))
        self.assertEqual(visual["url"].size, (4970, 3410))
        self.assertIn("answer_keys.json:", text["text"])
        for digest in doc["record_hashes"]:
            self.assertNotIn(digest, text["text"])

    def test_order_and_whitespace(self):
        reordered = dict(reversed(list(self.records.items())))
        reordered["123456"] = {"rank": 1, "points": [4, -2]}
        self.assertEqual(utils.process_results(self.doc, [json.dumps(reordered, indent=4)]), {"batch_exact": 1.0, "candidate_exact": 1.0})

    def test_record_errors(self):
        for record in ({"points": [-2, 4], "rank": 1}, {"points": [4, -2], "rank": True}, {"points": [4, -2], "rank": 1.0}, {}):
            prediction = {**self.records, "123456": record}
            self.assertEqual(utils.process_results(self.doc, [json.dumps(prediction)]), {"batch_exact": 0.0, "candidate_exact": 0.5})

    def test_missing_extra_and_swapped_ids(self):
        first, second = self.records.values()
        cases = [({"123456": first}, 0.5), ({**self.records, "000000": first}, 1.0), ({"123456": second, "456789": first}, 0.0)]
        for prediction, fraction in cases:
            self.assertEqual(utils.process_results(self.doc, [json.dumps(prediction)]), {"batch_exact": 0.0, "candidate_exact": fraction})

    def test_malformed_or_duplicate(self):
        for results in ([], [None], ["[]"], ["invalid"], ['{"123456": {}, "123456": {}}'], ['{"123456": {"rank": 0, "rank": 1, "points": [4,-2]}}']):
            self.assertEqual(utils.process_results(self.doc, results), {"batch_exact": 0.0, "candidate_exact": 0.0})
