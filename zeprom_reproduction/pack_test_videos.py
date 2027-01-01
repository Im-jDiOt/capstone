"""Package the 188 EgoPER test videos into independent size-limited ZIP files."""

import argparse
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


def plan_archives(video_dir, ids_file, max_mib):
    ids = [line.strip() for line in Path(ids_file).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(ids) != len(set(ids)) or len(ids) != 188:
        raise ValueError("Expected 188 unique test IDs")
    paths = {}
    for path in Path(video_dir).rglob("*"):
        if path.is_file() and path.stem in ids and path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
            if path.stem in paths:
                raise ValueError(f"More than one video matches {path.stem}")
            paths[path.stem] = path
    missing = set(ids) - paths.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} test videos: {', '.join(sorted(missing)[:10])}")

    limit = int(max_mib * 1024**2)
    if limit <= 1024**2:
        raise ValueError("The archive limit must exceed 1 MiB")
    budget = limit - 1024**2  # space for ZIP headers and directory entries
    groups = []
    current = []
    current_bytes = 0
    for video_id in ids:
        path = paths[video_id]
        size = path.stat().st_size
        if size > budget:
            raise ValueError(f"{path.name} is {size / 1024**2:.1f} MiB. Increase --max-mib or split that file separately.")
        if current and current_bytes + size > budget:
            groups.append((current, current_bytes))
            current = []
            current_bytes = 0
        current.append(path)
        current_bytes += size
    if current:
        groups.append((current, current_bytes))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", default="/data/local/datasets/egoper/raw_videos/trim_videos", help="EgoPER raw RGB video directory")
    parser.add_argument("--ids", default=str(Path(__file__).resolve().parent / "test_splits" / "test_video_ids.txt"), help="test_video_ids.txt")
    parser.add_argument("--out", default="/data/local/datasets/egoper/egoper_test_download", help="New output directory visible in Astrago")
    parser.add_argument("--max-mib", type=int, default=512, help="Maximum size of each ZIP in MiB")
    parser.add_argument("--dry-run", action="store_true", help="Show exact source size and archive count without writing")
    args = parser.parse_args()
    groups = plan_archives(args.video_dir, args.ids, args.max_mib)
    total = sum(size for _, size in groups)
    print(f"188 test videos: {total / 1024**3:.2f} GiB in {len(groups)} ZIP files")
    for index, (files, size) in enumerate(groups, 1):
        print(f"Part {index:03}: {len(files)} videos, {size / 1024**2:.1f} MiB")
    if args.dry_run:
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("egoper-test-*.zip")):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    for index, (files, _) in enumerate(groups, 1):
        archive = out / f"egoper-test-{index:03}.zip"
        temporary = archive.with_suffix(".zip.tmp")
        with ZipFile(temporary, "w", compression=ZIP_STORED, allowZip64=True) as zipped:
            for video in files:
                zipped.write(video, f"trim_videos/{video.name}")
        if temporary.stat().st_size > args.max_mib * 1024**2:
            raise ValueError(f"Archive exceeded the requested size: {temporary}")
        temporary.replace(archive)
        print(f"Saved {archive}", flush=True)


if __name__ == "__main__":
    main()
