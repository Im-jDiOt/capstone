"""Download and verify the pinned Qwen3.5-4B checkpoint on Astrago."""

import argparse
import hashlib
import json
import os
from pathlib import Path


MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="/data/local/datasets/models/Qwen3.5-4B")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(out.parent / ".hf_cache"))

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install the dependency: python3 -m pip install huggingface_hub") from exc

    print(f"Downloading {MODEL} ({REVISION}) to {out}", flush=True)
    snapshot_download(repo_id=MODEL, revision=REVISION, local_dir=str(out), max_workers=args.workers)
    metadata = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    files = {item.rfilename: item for item in metadata.siblings}
    for name in sorted(shards):
        path = out / name
        remote = files[name]
        if path.stat().st_size != remote.size or sha256(path) != remote.lfs.sha256:
            raise ValueError(f"Checkpoint verification failed: {name}")
        print(f"Verified {name}", flush=True)
    print(f"Ready: {out}", flush=True)


if __name__ == "__main__":
    main()
