"""EgoPER-v1 detection metrics on completed inference records, including failures."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare import read_json, write_json


FPS = 10
THRESHOLDS = np.arange(0.0, 1.0, 0.025)
FAILURE_SCORES = {"no_alarm": 0.0, "neutral": 0.5, "always_alarm": 1.0}


def ground_truth(row, frame_count=None):
    labels = row["labels"]
    spans = (np.asarray(labels["time_stamp"], dtype=float) * FPS).astype(np.float32)
    count = frame_count if frame_count is not None else int(spans[-1, 1]) + 1
    # AEM's rasterization initializes unspecified frames to class 0 and uses inclusive ends.
    action = np.zeros(count, dtype=int)
    error = np.zeros(count, dtype=bool)
    for (start, end), step, kind in zip(spans, labels["action"], labels["action_type"], strict=True):
        if start != end:
            action[int(start):int(end + 1)] = step
            error[int(start):int(end + 1)] = kind != 0
    return action, error


def prediction(record, frame_count, failure_score):
    scores = np.full(frame_count, failure_score, dtype=float)
    decisions = np.full(frame_count, failure_score > 0.5, dtype=bool)
    for segment in record.get("segments", []):
        if segment.get("status") != "ok":
            continue
        start = max(0, round(FPS * segment["start"]))
        end = min(frame_count, round(FPS * segment["end"]))
        score = float(segment["score"])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid detection score: {record['video_id']}")
        scores[start:end] = score
        decisions[start:end] = bool(segment["decision"])
    return scores, decisions


def runs(labels):
    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    return zip(np.r_[0, changes], np.r_[changes, len(labels)])


def segment_accuracy(action, error, predicted):
    correct = total = 0
    for start, end in runs(action):
        count = int(predicted[start:end].sum())
        length = end - start
        correct += (2 * count > length) if error[start] else (2 * count < length)
        total += 1
    return correct, total


def ranking_metrics(labels, scores):
    """Exact tied-score ROC AUC and non-interpolated average precision."""
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.cumsum(y)[ends]
    fp = ends + 1 - tp
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        raise ValueError("AUC/AP need both normal and error frames")
    recall = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    precision = tp / (tp + fp)
    auc = float(np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2))
    ap = float(np.sum(np.diff(recall) * precision))
    return auc, ap


def task_metrics(videos):
    gt = np.concatenate([error for action, error, score, decision in videos])
    score = np.concatenate([score for action, error, score, decision in videos])
    pos, neg = int(gt.sum()), int((~gt).sum())
    if not pos or not neg:
        raise ValueError("AUC/AP need both normal and error frames in each task")
    edas, tprs, fprs = [], [], []
    # AEM evaluates forty thresholds and computes frame-level ROC points.
    for threshold in THRESHOLDS:
        predicted = score > threshold
        tprs.append(float(predicted[gt].mean()))
        fprs.append(float(predicted[~gt].mean()))
        parts = [segment_accuracy(action, error, scores > threshold) for action, error, scores, _ in videos]
        edas.append(sum(correct for correct, _ in parts) / sum(total for _, total in parts))
    fpr = np.r_[0.0, sorted(fprs), 1.0]
    tpr = np.r_[0.0, sorted(tprs), 1.0]
    grid_auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    auc, ap = ranking_metrics(gt, score)
    fixed = [segment_accuracy(action, error, decision) for action, error, _, decision in videos]
    return {"videos": len(videos), "frames": len(gt), "EDA_40": float(np.mean(edas)),
            "AUC_40": grid_auc, "AUC_exact": auc, "AP_exact": ap,
            "EDA_decision": sum(correct for correct, _ in fixed) / sum(total for _, total in fixed)}


def score_group(rows, failure_score):
    tasks = defaultdict(list)
    for task, gt_action, gt_error, result in rows:
        score, decision = prediction(result, len(gt_action), failure_score)
        tasks[task].append((gt_action, gt_error, score, decision))
    metrics = {task: task_metrics(videos) for task, videos in sorted(tasks.items())}
    if not metrics:
        return {"videos": 0, "per_task": {}, "mean": None}
    keys = [key for key in next(iter(metrics.values())) if key not in {"videos", "frames"}]
    mean = {key: float(np.mean([metrics[task][key] for task in metrics])) for key in keys}
    return {"videos": len(rows), "per_task": metrics, "mean": mean}


def evaluate(manifest, annotation, results_root, frame_lengths=None):
    if manifest.get("annotation_version", "v1") != "v1":
        raise ValueError("Use evaluate_v2.py for the refined-label experiment")
    lookup = {(task, row["video_id"]): row for task, value in annotation.items() for row in value["segments"]}
    rows = []
    statuses = Counter()
    failed = []
    missing = []
    for video in manifest["videos"]:
        task, video_id = video["task"], video["video_id"]
        path = Path(results_root) / video_id / "result.json"
        if not path.exists():
            missing.append(video_id)
            continue
        result = read_json(path)
        status = result.get("status")
        if result.get("video_id") != video_id or result.get("task") != task or status not in {"ok", "stage1_failed", "stage2_failed"}:
            raise ValueError(f"Invalid inference result at {path}")
        statuses[status] += 1
        if status != "ok":
            failed.append({"video_id": video_id, "task": task, "status": status,
                           "reason": result.get("reason"), "failed_segments": result.get("failed_segments")})
        action, error = ground_truth(lookup[task, video_id], frame_lengths[video_id] if frame_lengths else None)
        rows.append((task, action, error, result))
    if missing:
        raise ValueError(f"{len(missing)} videos have not finished inference; cannot score full test. First: {missing[:5]}")
    if len(rows) != manifest["expected_count"] or len({result["video_id"] for _, _, _, result in rows}) != len(rows):
        raise ValueError("Test set count or uniqueness mismatch")

    valid = [row for row in rows if row[-1]["status"] != "stage1_failed"]
    return {
        "expected_videos": manifest["expected_count"], "completed_videos": len(rows),
        "statuses": dict(statuses), "valid_stage1_fraction": len(valid) / len(rows),
        "complete_inference_fraction": statuses["ok"] / len(rows), "failed_videos": failed,
        "paper_style_stage1_valid_subset": score_group(valid, 0.0),
        "all_videos": {policy: score_group(rows, score) for policy, score in FAILURE_SCORES.items()},
        "metric_note": "10 Hz annotations; AEM-style threshold grid and strict segment majority; exact AP and ROC AUC also reported. Missing runs are refused; model failures are retained. Values are fractions.",
        "frame_lengths": "I3D feature lengths" if frame_lengths else "annotation final timestamp (approximate)",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--feature-audit", help="data_audit.json with I3D feature_frame_lengths")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lengths = read_json(args.feature_audit)["feature_frame_lengths"] if args.feature_audit else None
    result = evaluate(read_json(args.manifest), read_json(args.annotation), args.results, lengths)
    write_json(args.output, result)
    print(json.dumps({"statuses": result["statuses"], "coverage": result["valid_stage1_fraction"],
                      "valid_subset": result["paper_style_stage1_valid_subset"]["mean"],
                      "all_videos": {key: value["mean"] for key, value in result["all_videos"].items()}}, indent=2))
