"""ED F1@0.5 for a separate run using GTG2Vid's refined EgoPER task labels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluate import FAILURE_SCORES, prediction, runs
from prepare import read_json, write_json


def read_refined_labels(root, task, video_id):
    path = Path(root) / task / "refined_label_v3" / f"{video_id}.txt"
    matches = [path] if path.is_file() else [candidate for candidate in Path(root).rglob(f"{video_id}.txt")
                                            if candidate.parent.name == "refined_label_v3"]
    if len(matches) != 1:
        raise ValueError(f"Expected one refined GT label file for {video_id}; got {matches}")
    errors = []
    for line in matches[0].read_text(encoding="utf-8-sig").splitlines():
        fields = line.split("|")
        if len(fields) < 2:
            raise ValueError(f"Invalid frame label in {matches[0]}")
        errors.append(fields[1].strip() != "Normal")
    if not errors:
        raise ValueError(f"Empty refined GT for {video_id}")
    return np.asarray(errors, dtype=bool)


def segments(labels):
    return [(int(labels[start]), start, end) for start, end in runs(labels)]


def class_counts(gt, predicted):
    """GTG2Vid's best-IoU, one-hit-per-GT matching on binary frame runs."""
    truth = segments(gt)
    preds = segments(predicted)
    counts = np.zeros((2, 3), dtype=int)  # TP, FP, FN by class
    hits = set()
    for label, start, end in preds:
        overlaps = [max(0, min(end, gt_end) - max(start, gt_start)) /
                    max(1, max(end, gt_end) - min(start, gt_start)) if label == gt_label else 0
                    for gt_label, gt_start, gt_end in truth]
        index = int(np.argmax(overlaps))
        if overlaps[index] >= 0.5 and index not in hits:
            counts[label, 0] += 1
            hits.add(index)
        else:
            counts[label, 1] += 1
    for index, (label, _, _) in enumerate(truth):
        if index not in hits:
            counts[label, 2] += 1
    return counts


def score(rows, failure_score):
    task_counts = defaultdict(lambda: np.zeros((2, 3), dtype=int))
    for task, gt, result in rows:
        _, decision = prediction(result, len(gt), failure_score)
        task_counts[task] += class_counts(gt, decision)
    metrics = {}
    for task, counts in task_counts.items():
        f1 = []
        for tp, fp, fn in counts:
            denom = 2 * tp + fp + fn
            f1.append(float(2 * tp / denom) if denom else 0.0)
        metrics[task] = {"normal_F1": f1[0], "error_F1": f1[1], "ED_F1@0.5": float(np.mean(f1))}
    mean = {key: float(np.mean([m[key] for m in metrics.values()]))
            for key in next(iter(metrics.values()))} if metrics else None
    return {"videos": len(rows), "per_task": metrics, "mean": mean}


def evaluate(manifest, label_root, results_root):
    if manifest.get("annotation_version") != "v2":
        raise ValueError("Refined step list inference is required; build the manifest with --refined-actions")
    rows = []
    statuses = Counter()
    for video in manifest["videos"]:
        task, video_id = video["task"], video["video_id"]
        result = read_json(Path(results_root) / video_id / "result.json")
        status = result.get("status")
        if result.get("video_id") != video_id or result.get("task") != task or status not in {"ok", "stage1_failed", "stage2_failed"}:
            raise ValueError(f"Invalid inference result: {video_id}")
        statuses[status] += 1
        rows.append((task, read_refined_labels(label_root, task, video_id), result))
    if len(rows) != manifest["expected_count"] or len({result["video_id"] for _, _, result in rows}) != len(rows):
        raise ValueError("Test set count or uniqueness mismatch")
    subset = [row for row in rows if row[-1]["status"] != "stage1_failed"]
    return {"statuses": dict(statuses), "valid_stage1_fraction": len(subset) / len(rows),
            "paper_style_stage1_valid_subset": score(subset, 0.0),
            "all_videos": {policy: score(rows, value) for policy, value in FAILURE_SCORES.items()},
            "metric_note": "Binary runs at 10 Hz, class-specific F1 from task-level counts, mean over tasks. GTG2Vid-inspired matching with half-open frame intervals."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--refined-root", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_json(args.output, evaluate(read_json(args.manifest), args.refined_root, args.results))
