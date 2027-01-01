"""Inspect EgoPER annotations and build a manifest from the official test lists."""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def steps_for(task):
    return ["background" if label == 0 else name
            for name, label in sorted(task["action2idx"].items(), key=lambda item: item[1])]


def audit(annotation):
    data = read_json(annotation)
    tasks = {}
    for name, task in data.items():
        counts = Counter("error" if any(row["labels"]["action_type"]) else "normal"
                         for row in task["segments"])
        tasks[name] = {"videos": len(task["segments"]), "by_annotation": dict(counts),
                       "steps": steps_for(task)}
    return {"annotation": str(Path(annotation).resolve()),
            "total_annotated_videos": sum(task["videos"] for task in tasks.values()),
            "official_test_split_verified": False, "tasks": tasks}


def feature_lengths(archive):
    import numpy as np
    lengths = {}
    with zipfile.ZipFile(archive) as outer:
        for name in outer.namelist():
            if not name.endswith("_i3d_2048.zip"):
                continue
            with outer.open(name) as nested, zipfile.ZipFile(nested) as inner:
                for feature in inner.namelist():
                    if not feature.endswith(".npy"):
                        continue
                    with inner.open(feature) as file:
                        version = np.lib.format.read_magic(file)
                        if version == (1, 0):
                            shape, _, _ = np.lib.format.read_array_header_1_0(file)
                        elif version == (2, 0):
                            shape, _, _ = np.lib.format.read_array_header_2_0(file)
                        else:
                            raise ValueError(f"Unsupported NPY header: {feature}, {version}")
                    lengths[Path(feature).stem] = shape[0]
    return lengths


def index_files(root):
    files = {}
    for path in Path(root).rglob("*"):
        if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}:
            files.setdefault(path.stem.lower(), []).append(path.resolve())
    return files


def find_test_list(root, task):
    matches = [path for path in Path(root).rglob("test.txt")
               if task.lower() in {part.lower() for part in path.parts}]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one official test.txt for {task}; found {matches}")
    return matches[0]


def build_manifest(annotation, root, expected_count=188, refined_actions=None, split_root=None):
    data = read_json(annotation)
    files = index_files(root)
    refined = read_json(refined_actions) if refined_actions else None
    videos = []
    for task_name, task in data.items():
        annotation_ids = {row["video_id"] for row in task["segments"]}
        split = find_test_list(split_root or root, task_name)
        ids = [Path(line.strip()).stem for line in split.read_text(encoding="utf-8-sig").splitlines()
               if line.strip()]
        if len(ids) != len(set(ids)) or not set(ids) <= annotation_ids:
            raise ValueError(f"Duplicate or unknown test IDs in {split}")
        for video_id in ids:
            matches = files.get(video_id.lower(), [])
            if len(matches) != 1:
                raise ValueError(f"Expected one raw RGB video for {video_id}; found {matches}")
            action_map = {"action2idx": refined[task_name]} if refined else task
            videos.append({"task": task_name, "video_id": video_id,
                           "path": str(matches[0]), "steps": steps_for(action_map)})
    if len(videos) != expected_count:
        raise ValueError(f"Expected {expected_count} test videos, found {len(videos)}")
    if len({row["video_id"] for row in videos}) != len(videos):
        raise ValueError("Video IDs must be globally unique")
    return {"expected_count": expected_count, "annotation_version": "v2" if refined else "v1", "videos": videos}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--dataset-root", help="Directory with RGB videos and official test.txt files")
    parser.add_argument("--split-root", help="Separate directory containing the task-specific test.txt files")
    parser.add_argument("--feature-archive", help="Existing EgoPER.zip to inspect I3D feature lengths")
    parser.add_argument("--refined-actions", help="GTG2Vid action2idx.json for EgoPER-v2 inference")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.dataset_root:
        result = build_manifest(args.annotation, args.dataset_root, refined_actions=args.refined_actions, split_root=args.split_root)
        print(f"Verified {len(result['videos'])} test videos")
    else:
        result = audit(args.annotation)
        print(f"Inspected {result['total_annotated_videos']} annotated videos; official test split not verified")
    if args.feature_archive:
        result["feature_frame_lengths"] = feature_lengths(args.feature_archive)
        print(f"Read {len(result['feature_frame_lengths'])} I3D feature headers")
    write_json(args.output, result)
