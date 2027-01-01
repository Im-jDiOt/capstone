"""Run the complete 188-video EgoPER-v1 ZeProM experiment on Astrago."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from download_model import MODEL, REVISION
from prepare import build_manifest, read_json, write_json


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = Path("/data/local/datasets")
EXPECTED_TASKS = {"coffee", "oatmeal", "pinwheels", "quesadilla", "tea"}


def annotation_path(dataset, override):
    if override:
        return Path(override).resolve(strict=True)
    direct = dataset / "annotation.json"
    if direct.is_file():
        return direct
    matches = []
    for candidate in dataset.rglob("annotation.json"):
        try:
            value = read_json(candidate)
            if set(value) == EXPECTED_TASKS and all("segments" in task for task in value.values()):
                matches.append(candidate)
        except (OSError, TypeError, ValueError):
            continue
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1 and len({hashlib.sha256(path.read_bytes()).hexdigest() for path in matches}) == 1:
        return matches[0]
    raise ValueError(f"Expected one original EgoPER annotation.json in {dataset}; found {matches}. "
                     f"Upload the original annotation to {direct} or use --annotation PATH")


def model_check(path):
    index = read_json(path / "model.safetensors.index.json")
    for name in ("config.json", "tokenizer.json", "video_preprocessor_config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    files = [path / name for name in sorted(set(index["weight_map"].values()))]
    size = sum(file.stat().st_size for file in files)
    if size < index["metadata"]["total_size"]:
        raise ValueError("Model checkpoint files are smaller than the weight index expects")
    print(f"Model: {path} ({size / 1e9:.2f} GB, {len(files)} weight shards)", flush=True)


def prepare_run(args):
    dataset = Path(args.dataset_root).resolve(strict=True)
    videos = Path(args.video_dir).resolve(strict=True) if args.video_dir else dataset / "raw_videos" / "trim_videos"
    annotation = annotation_path(dataset, args.annotation)
    manifest = build_manifest(annotation, videos, split_root=HERE / "test_splits")
    if set(row["task"] for row in manifest["videos"]) != EXPECTED_TASKS:
        raise ValueError("Manifest must contain all five EgoPER tasks")
    model_check(Path(args.model).resolve())
    output = Path(args.output).resolve()
    media_root = Path(args.media_root).resolve()
    if not videos.resolve().is_relative_to(media_root) or not output.is_relative_to(media_root):
        raise ValueError(f"Videos and output clips must be under --media-root {media_root}")
    output.mkdir(parents=True, exist_ok=True)
    manifest_file = output / "manifest_v1.json"
    if manifest_file.exists() and read_json(manifest_file) != manifest:
        raise ValueError("The input manifest changed; use a new --output folder")
    write_json(manifest_file, manifest)
    audit = Path(args.feature_audit).resolve(strict=True) if args.feature_audit else None
    if not audit:
        candidates = [dataset / "data_audit.json", HERE / "data_audit.json",
                      HERE / "test_splits" / "i3d_frame_lengths.json"]
        audit = next((candidate for candidate in candidates if candidate.is_file()), None)
    if audit:
        lengths = read_json(audit)["feature_frame_lengths"]
        missing = [row["video_id"] for row in manifest["videos"] if row["video_id"] not in lengths]
        if missing:
            raise ValueError(f"Feature audit is missing {len(missing)} test video lengths")
        print(f"I3D frame lengths: {audit}", flush=True)
    else:
        print("I3D frame length audit unavailable: scoring will use annotation timestamp lengths.", flush=True)
    print(f"Annotation: {annotation}", flush=True)
    print(f"RGB test videos: {len(manifest['videos'])}/188 verified", flush=True)
    print(f"Results: {output}", flush=True)
    return annotation, manifest_file, audit


def dependency_check():
    missing = []
    for command in ("vllm", "ffmpeg", "ffprobe"):
        if not shutil.which(command):
            missing.append(command)
    if not importlib.util.find_spec("numpy"):
        missing.append("numpy")
    if missing:
        raise RuntimeError(f"Missing tools: {', '.join(missing)}. Install vllm/numpy with pip and FFmpeg with apt-get.")
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}; "
          f"CUDA available: {cuda_available}; visible GPUs: {torch.cuda.device_count()}", flush=True)
    if not cuda_available:
        raise RuntimeError("CUDA is unavailable in this workload. Check Astrago GPU allocation and the CUDA-enabled PyTorch installation before launching vLLM.")
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(f"GPU {index}: {properties.name} ({properties.total_memory / 2**30:.1f} GiB)", flush=True)
    try:
        import vllm._C  # noqa: F401 - verify the compiled CUDA extension is loadable
    except (ImportError, OSError) as error:
        raise RuntimeError(f"vLLM {importlib.metadata.version('vllm')} CUDA extension failed to load: {error}") from error


def server_command(args):
    return ["vllm", "serve", str(Path(args.model).resolve()), "--served-model-name", MODEL,
            "--host", "127.0.0.1", "--port", str(args.port),
            "--dtype", "bfloat16", "--max-model-len", "32768", "--max-num-seqs", "1",
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--limit-mm-per-prompt", '{"video":1,"image":0}',
            "--structured-outputs-config", '{"backend":"xgrammar"}',
            "--media-io-kwargs", '{"video":{"num_frames":-1}}',
            "--logprobs-mode", "raw_logprobs", "--trust-request-mm-kwargs",
            "--allowed-local-media-path", str(Path(args.media_root).resolve())]


def wait_server(process, port, log_path):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 32768))
                detail = stream.read().decode("utf-8", errors="replace")
            print("Last vLLM startup log lines:\n" + "\n".join(detail.splitlines()[-60:]), flush=True)
            raise RuntimeError(f"vLLM exited ({process.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
                models = json.load(response)["data"]
            if any(model["id"] == MODEL for model in models):
                print("vLLM ready", flush=True)
                return
        except (OSError, urllib.error.URLError, ValueError, KeyError):
            pass
        time.sleep(3)
    raise RuntimeError(f"vLLM startup timed out; see {log_path}")


def stop_server(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run(args, annotation, manifest, audit):
    output = Path(args.output).resolve()
    results = output / "predictions"
    logs = output / "vllm.log"
    command = server_command(args)
    settings = {"model": MODEL, "revision": REVISION, "server_command": command,
                "vllm_version": importlib.metadata.version("vllm"), "stage1_tokens": args.stage1_tokens,
                "stage2_tokens": args.stage2_tokens, "boundary_tolerance": args.boundary_tolerance,
                "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest()}
    settings_file = output / "experiment_config.json"
    if settings_file.exists() and read_json(settings_file) != settings:
        if any(results.glob("*/stage1.json")) or any(results.glob("*/result.json")):
            raise ValueError("Inference settings changed. Use a new --output folder or restore the original settings.")
        print("Updating launch settings because no video predictions have been saved yet.", flush=True)
    write_json(settings_file, settings)
    rows = read_json(manifest)["videos"]
    selected = rows[:args.limit]
    if not all((results / row["video_id"] / "result.json").is_file() for row in selected):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", args.port)) == 0:
                raise RuntimeError(f"Port {args.port} is already in use. Stop the other experiment before retrying.")
        print(f"Starting vLLM; server log: {logs}", flush=True)
        with logs.open("a", encoding="utf-8") as stream:
            server = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_server(server, args.port, logs)
                infer = [sys.executable, "-u", str(HERE / "infer.py"), "--manifest", str(manifest),
                         "--output", str(results), "--base-url", f"http://127.0.0.1:{args.port}/v1",
                         "--tokenizer-dir", str(Path(args.model).resolve()),
                         "--stage1-tokens", str(args.stage1_tokens), "--stage2-tokens", str(args.stage2_tokens),
                         "--boundary-tolerance", str(args.boundary_tolerance)]
                if args.limit is not None:
                    infer += ["--limit", str(args.limit)]
                subprocess.run(infer, check=True)
            finally:
                stop_server(server)
    if not all((results / row["video_id"] / "result.json").is_file() for row in rows):
        print("Pilot finished. Run without --limit to finish all 188 and calculate metrics.", flush=True)
        return
    evaluator = [sys.executable, "-u", str(HERE / "evaluate.py"), "--manifest", str(manifest),
                 "--annotation", str(annotation), "--results", str(results),
                 "--output", str(output / "metrics_v1.json")]
    if audit:
        evaluator += ["--feature-audit", str(audit)]
    subprocess.run(evaluator, check=True)
    print(f"Full 188-video evaluation finished: {output / 'metrics_v1.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DATA / "egoper"))
    parser.add_argument("--video-dir", help="Override the default raw_videos/trim_videos directory")
    parser.add_argument("--annotation", help="Original EgoPER annotation.json")
    parser.add_argument("--feature-audit", help="Optional data_audit.json for exact I3D frame counts")
    parser.add_argument("--model", default=str(DATA / "models" / "Qwen3.5-4B"))
    parser.add_argument("--media-root", default=str(DATA))
    parser.add_argument("--output", default=str(PROJECT / "runs" / "astrago_v1"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--stage1-tokens", type=int, default=8192)
    parser.add_argument("--stage2-tokens", type=int, default=512)
    parser.add_argument("--boundary-tolerance", type=float, default=2.0)
    parser.add_argument("--limit", type=int, choices=range(1, 189), metavar="1..188", help="Optional pilot subset")
    parser.add_argument("--check", action="store_true", help="Verify all data, model files and dependencies without inference")
    parser.add_argument("--background", action="store_true", help="Detach the experiment from the web terminal (Linux)")
    args = parser.parse_args()
    if args.background and args.check:
        parser.error("Use --check separately from --background")

    annotation, manifest, audit = prepare_run(args)
    dependency_check()
    if args.check:
        if shutil.which("nvidia-smi"):
            subprocess.run(["nvidia-smi"], check=True)
        print("Preflight passed; no inference has been run.", flush=True)
        return
    output = Path(args.output).resolve()
    if args.background:
        log = output / "run.log"
        with log.open("a", encoding="utf-8") as stream:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                      *[argument for argument in sys.argv[1:] if argument != "--background"]],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print(f"Started PID {child.pid}; monitor with: tail -f {log}", flush=True)
        return

    import fcntl  # The Astrago runner is for Linux.
    with (output / "run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"An experiment is already running in {output}") from error
        run(args, annotation, manifest, audit)


if __name__ == "__main__":
    main()
