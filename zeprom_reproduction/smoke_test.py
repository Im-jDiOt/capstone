"""Local regression checks for invalid-output accounting (synthetic responses only)."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import evaluate, ranking_metrics
from evaluate_v2 import class_counts
from infer import InvalidOutput, boolean_probability, validate_segmentation
from prepare import write_json


def choice(segments, finish="stop"):
    return {"finish_reason": finish, "message": {"content": json.dumps({"segments": segments})}}


def segment(start, end):
    return {"start_time_sec": start, "end_time_sec": end, "matched_step": "step", "action_description": "action"}


class SmokeTests(unittest.TestCase):
    def test_stage1_valid_and_repeated(self):
        result = validate_segmentation(choice([segment(0, 5), segment(5, 10)]), 10, ["step"])
        self.assertEqual(len(result), 2)
        with self.assertRaises(InvalidOutput):
            validate_segmentation(choice([segment(0, 5), segment(0, 5)]), 10, ["step"])
        with self.assertRaises(InvalidOutput):
            validate_segmentation(choice([segment(0, 5)], "length"), 10, ["step"])

    def test_token_probability(self):
        alternatives = [{"token": "T", "logprob": math.log(0.2)}, {"token": "True", "logprob": math.log(0.4)},
                        {"token": "False", "logprob": math.log(0.4)}]
        choice = {"logprobs": {"content": [{**alternatives[1], "top_logprobs": alternatives}]}}
        self.assertAlmostEqual(boolean_probability(choice), 0.6)

    def test_full_test_keeps_failure_and_refuses_unfinished(self):
        labels = {"action": [1, 2], "action_type": [0, 1], "time_stamp": [[0, 0.9], [1, 1.9]]}
        annotation = {"task": {"segments": [{"video_id": name, "labels": labels} for name in ("good", "failed")]}}
        manifest = {"expected_count": 2, "videos": [{"task": "task", "video_id": name} for name in ("good", "failed")]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            good = {"task": "task", "video_id": "good", "status": "ok", "segments": [
                {"start": 0, "end": 1, "status": "ok", "score": 0.0, "decision": False},
                {"start": 1, "end": 2, "status": "ok", "score": 1.0, "decision": True}]}
            write_json(root / "good" / "result.json", good)
            with self.assertRaisesRegex(ValueError, "not finished"):
                evaluate(manifest, annotation, root)
            write_json(root / "failed" / "result.json", {"task": "task", "video_id": "failed", "status": "stage1_failed", "segments": []})
            result = evaluate(manifest, annotation, root)
        self.assertEqual(result["valid_stage1_fraction"], 0.5)
        self.assertEqual(result["paper_style_stage1_valid_subset"]["mean"]["AUC_exact"], 1.0)
        self.assertEqual(result["all_videos"]["no_alarm"]["videos"], 2)
        self.assertAlmostEqual(result["all_videos"]["no_alarm"]["mean"]["AUC_exact"], 0.75)
        self.assertAlmostEqual(result["all_videos"]["no_alarm"]["mean"]["EDA_decision"], 0.75)

    def test_rank_ties_and_v2_matching(self):
        truth = np.asarray([False, False, True, True])
        self.assertEqual(ranking_metrics(truth, np.zeros(4)), (0.5, 0.5))
        self.assertEqual(ranking_metrics(truth, truth.astype(float)), (1.0, 1.0))
        np.testing.assert_array_equal(class_counts(truth, truth), [[1, 0, 0], [1, 0, 0]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
