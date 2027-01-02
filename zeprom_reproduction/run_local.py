"""Run the same ZeProM prompts and EgoPER-v1 evaluation on a local CUDA GPU."""

import argparse
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import re
from functools import partial
from pathlib import Path
import subprocess
import time

import av
import imageio_ffmpeg
import torch
import xgrammar as xgr
from filelock import FileLock
from transformers import AutoProcessor, BitsAndBytesConfig, LogitsProcessor, Qwen3_5ForConditionalGeneration, StoppingCriteria
from transformers.integrations import sdpa_attention
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.video_utils import load_video

from download_model import MODEL, REVISION, sha256
from evaluate import evaluate
from infer import InvalidOutput, boolean_prefix_token_ids, run_manifest, segmentation_prompt, segmentation_schema, validate_segment
from prepare import build_manifest, read_json, write_json


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WEIGHT_HASHES = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
FALLBACK_PRECISIONS = ("bf16", "int8", "nf4")


def duration_of_video(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        duration = float(container.duration / av.time_base) if container.duration else float(stream.duration * stream.time_base)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {path}")
    return duration


def write_clip(video, start, end, output):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-ss", str(start), "-i", str(video),
                    "-t", str(end - start), "-map", "0:v:0", "-an", "-c:v", "libx264", "-crf", "18",
                    "-preset", "veryfast", str(output)], check=True)


class GrammarMask(LogitsProcessor):
    """Apply XGrammar's token mask with native PyTorch on Windows CUDA."""

    def __init__(self, grammar):
        self.matcher = xgr.GrammarMatcher(grammar)
        self.mask = xgr.allocate_token_bitmask(1, grammar.tokenizer_info.vocab_size)
        self.started = False

    def __call__(self, input_ids, scores):
        if torch.isnan(scores).any() or torch.isposinf(scores).any():
            raise RuntimeError("Non-finite model logits; stop inference instead of scoring an infrastructure failure")
        if self.started and not self.matcher.accept_token(int(input_ids[0, -1])):
            raise RuntimeError("Previously generated token does not match the output grammar")
        self.started = True
        if not self.matcher.is_terminated():
            self.matcher.fill_next_token_bitmask(self.mask)
            xgr.apply_token_bitmask_inplace(scores, self.mask.to(scores.device), backend="torch_native")
        return scores


def invalid_segmentation_prefix(text, duration, allowed, tolerance):
    """Stop only when a fully generated segment is already invalid under the final validator."""
    array = re.match(r'\s*\{\s*"segments"\s*:\s*\[', text)
    if not array:
        return None
    decoder = json.JSONDecoder()
    offset = array.end()
    cursor = 0.0
    while offset < len(text):
        while offset < len(text) and text[offset] in " \t\r\n,":
            offset += 1
        if offset >= len(text) or text[offset] == "]":
            break
        try:
            item, offset = decoder.raw_decode(text, offset)
        except json.JSONDecodeError:
            break  # A partial segment can still become valid.
        try:
            segment = validate_segment(item, duration, allowed, cursor, tolerance)
        except InvalidOutput as error:
            return str(error)
        cursor = segment["end"]
    return None


class GenerationMonitor(StoppingCriteria):
    def __init__(self, tokenizer, prompt_tokens, max_tokens, *, progress_every=128, partial_path=None,
                 duration=None, allowed=None, tolerance=2.0):
        self.tokenizer = tokenizer
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.progress_every = progress_every
        self.partial_path = partial_path
        self.duration = duration
        self.allowed = allowed
        self.tolerance = tolerance
        self.first_time = None
        self.last_time = None
        self.reason = None
        self.keep = torch.zeros(1, dtype=torch.bool, device="cuda")
        self.stop = torch.ones(1, dtype=torch.bool, device="cuda")

    def __call__(self, input_ids, scores, **kwargs):
        count = input_ids.shape[-1] - self.prompt_tokens
        self.last_time = time.monotonic()
        if self.first_time is None:
            self.first_time = self.last_time
        reporting = count % self.progress_every == 0
        checking = self.duration is not None and count % 16 == 0
        if reporting or checking:
            text = self.tokenizer.decode(input_ids[0, self.prompt_tokens:].tolist(), skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
            if checking:
                self.reason = invalid_segmentation_prefix(text, self.duration, self.allowed, self.tolerance)
            if reporting or self.reason:
                speed = (count - 1) / max(self.last_time - self.first_time, 0.001)
                print(f"    generated {count}/{self.max_tokens} tokens | {speed:.2f} tok/s", flush=True)
                if self.partial_path:
                    write_json(self.partial_path, {"status": "generating" if not self.reason else "invalid_segmentation",
                                                   "tokens": count, "content": text, "tokens_per_second": speed,
                                                   "reason": self.reason})
        if self.reason:
            print(f"    Early termination: {self.reason}", flush=True)
        return self.stop if self.reason else self.keep


class LocalClient:
    def __init__(self, model_path, precision, boundary_tolerance=2.0):
        self.precision = precision
        self.processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.stop_ids = sorted({self.tokenizer.eos_token_id, self.tokenizer.pad_token_id})
        self.prefix_ids = boolean_prefix_token_ids(model_path)
        options = {"dtype": torch.bfloat16, "device_map": {"": 0}, "attn_implementation": "sdpa",
                   "local_files_only": True}
        if precision == "int8":
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
        elif precision == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"])
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_path), **options).eval()
        vocabulary = self.model.config.text_config.vocab_size
        info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=vocabulary, stop_token_ids=self.stop_ids)
        self.compiler = xgr.GrammarCompiler(info, max_threads=4)
        self.grammars = {}
        self.cached_key = None
        self.cached_video = None
        self.cached_metadata = None
        self.cached_features = None
        self.output_dir = None
        self.boundary_tolerance = boundary_tolerance
        self.last_peak = 0
        print(f"Loaded {precision} model; GPU reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)

    def inputs_for(self, video, prompt):
        path = Path(video).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key != self.cached_key:
            self.cached_video = self.cached_metadata = self.cached_features = None
            sample = partial(self.processor.video_processor.sample_frames, fps=1)
            self.cached_video, self.cached_metadata = load_video(str(path), backend="pyav", sample_indices_fn=sample)
            self.cached_key = key
        messages = [{"role": "user", "content": [{"type": "video", "path": str(path)},
                                                   {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text], videos=[self.cached_video], video_metadata=[self.cached_metadata],
                                do_sample_frames=False, cap_pixels_per_frame=True, return_tensors="pt")
        return inputs.to(device="cuda:0", dtype=torch.bfloat16)

    def compiled_grammar(self, structured):
        key = json.dumps(structured, ensure_ascii=False)
        if key not in self.grammars:
            if "json" in structured:
                grammar = self.compiler.compile_json_schema(structured["json"])
            else:
                choices = " | ".join(json.dumps(choice) for choice in structured["choice"])
                grammar = self.compiler.compile_grammar(f"root ::= {choices}")
            self.grammars[key] = grammar
        return self.grammars[key]

    def direct_logprobs(self, logits, first_token):
        probabilities = torch.log_softmax(logits[0].float(), dim=-1)
        ids = set(torch.topk(probabilities, 20).indices.tolist()) | set(self.prefix_ids) | {first_token}
        ids = sorted(ids)
        scores = probabilities[ids].tolist()
        alternatives = [{"token": self.tokenizer.decode([token_id], skip_special_tokens=False), "logprob": score}
                        for token_id, score in zip(ids, scores)]
        sampled = alternatives[ids.index(first_token)]
        return {"content": [{**sampled, "top_logprobs": alternatives}]}

    @torch.inference_mode()
    def call(self, video, prompt, structured, max_tokens, logprobs=False, *, benchmark=False):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        inputs = self.inputs_for(video, prompt)
        input_count = int(inputs["input_ids"].shape[-1])
        video_tokens = int((inputs["input_ids"] == self.model.config.video_token_id).sum().item())
        torch.cuda.synchronize()
        prepared = time.monotonic()
        mask = GrammarMask(self.compiled_grammar(structured))
        schema = structured.get("json", {}).get("properties", {}).get("segments")
        is_stage1 = schema is not None and max_tokens > 1 and not benchmark
        allowed = set(schema["items"]["properties"]["matched_step"]["enum"]) if is_stage1 else None
        partial_path = self.output_dir / Path(video).stem / "stage1_partial.json" if is_stage1 and self.output_dir else None
        monitor = GenerationMonitor(self.tokenizer, input_count, max_tokens, progress_every=32 if benchmark else 128,
                                    partial_path=partial_path, duration=duration_of_video(video) if is_stage1 else None,
                                    allowed=allowed, tolerance=self.boundary_tolerance)
        backends = [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION, torch.nn.attention.SDPBackend.CUDNN_ATTENTION,
                    torch.nn.attention.SDPBackend.FLASH_ATTENTION]
        with torch.nn.attention.sdpa_kernel(backends):
            if self.cached_features is None:
                features = self.model.get_video_features(inputs.pop("pixel_values_videos"), inputs["video_grid_thw"], return_dict=True)
                self.cached_features = BaseModelOutputWithPooling(pooler_output=features.pooler_output)
                del features
            else:
                inputs.pop("pixel_values_videos")
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, num_beams=1,
                                         use_cache=True, eos_token_id=self.stop_ids, pad_token_id=self.tokenizer.pad_token_id,
                                         mm_encoder_outputs={"video": self.cached_features}, logits_processor=[mask],
                                         stopping_criteria=[monitor], return_dict_in_generate=True, output_logits=logprobs)
        tokens = output.sequences[0, input_count:].tolist()
        if not tokens:
            raise RuntimeError("Model returned no output tokens")
        choice = {"message": {"content": self.tokenizer.decode(tokens, skip_special_tokens=True,
                                                                  clean_up_tokenization_spaces=False)},
                  "finish_reason": "invalid_segmentation" if monitor.reason else "stop" if tokens[-1] in self.stop_ids else "length",
                  "input_tokens": input_count, "video_tokens": video_tokens, "output_tokens": len(tokens)}
        if monitor.reason:
            choice["invalid_reason"] = monitor.reason
        if monitor.first_time is not None and len(tokens) > 1:
            choice["decode_seconds"] = monitor.last_time - monitor.first_time
            choice["tokens_per_second"] = (len(tokens) - 1) / max(choice["decode_seconds"], 0.001)
        if logprobs:
            choice["logprobs"] = self.direct_logprobs(output.logits[0], tokens[0])
        torch.cuda.synchronize()
        self.last_peak = torch.cuda.max_memory_reserved()
        elapsed = time.monotonic() - started
        choice["processing_seconds"] = elapsed
        print(f"    {Path(video).name}: input {input_count} ({video_tokens} visual), "
              f"output {len(tokens)} tokens, prepare {prepared - started:.1f}s, "
              f"generate {elapsed - (prepared - started):.1f}s, peak {self.last_peak / 2**30:.2f} GiB, "
              f"{choice['finish_reason']}", flush=True)
        return choice


def largest_input(rows, model_path):
    """Select a high-token video by metadata only for the memory preflight."""
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True).video_processor
    size = processor.size
    factor = processor.patch_size * processor.merge_size
    def estimated_tokens(row):
        with av.open(row["path"]) as container:
            stream = container.streams.video[0]
            frames = min(max(int(stream.frames / float(stream.average_rate)), processor.min_frames), processor.max_frames, stream.frames)
            pixels = max(min(processor.max_video_tokens * factor**2, size["longest_edge"] // frames),
                         int(size["shortest_edge"] * 1.05))
            height, width = smart_resize(frames, stream.height, stream.width, processor.temporal_patch_size,
                                         factor, size["shortest_edge"], pixels * frames)
            temporal = math.ceil(frames / processor.temporal_patch_size)
            return temporal * (height * width // factor**2 + 8)
    return max(rows, key=estimated_tokens)


def clean_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def configure_gdn(backend):
    # The Windows FLA prefill kernel is optional. Keep the reference single-token
    # recurrent update for both modes so every generated token uses the same path.
    modeling_qwen3_5.torch_recurrent_gated_delta_rule = inspect.unwrap(modeling_qwen3_5.torch_recurrent_gated_delta_rule)
    if backend == "reference":
        modeling_qwen3_5.torch_chunk_gated_delta_rule = inspect.unwrap(modeling_qwen3_5.torch_chunk_gated_delta_rule)
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    print(f"Gated DeltaNet prefill: {backend}; autoregressive recurrence: PyTorch", flush=True)


def configure_sdpa():
    # Windows CUDA PyTorch's efficient attention kernel requires equal query/KV
    # head counts. Transformers already implements the mathematically equivalent
    # KV expansion; disable native GQA to keep long-context SDPA out of the math kernel.
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    print("SDPA: explicit KV-head expansion; fused kernels only", flush=True)


def choose_client(args, rows, saved_precision=None):
    if saved_precision:
        if args.precision not in {"auto", saved_precision}:
            raise ValueError("Existing run used a different model precision; choose a new output directory")
        return LocalClient(args.model, saved_precision, args.boundary_tolerance), saved_precision
    candidates = FALLBACK_PRECISIONS if args.precision == "auto" else (args.precision,)
    probe = largest_input(rows, args.model)
    print(f"Memory preflight: {probe['video_id']} (selected by estimated input size)", flush=True)
    for precision in candidates:
        client = None
        try:
            print(f"Testing {precision} precision", flush=True)
            client = LocalClient(args.model, precision, args.boundary_tolerance)
            client.call(probe["path"], segmentation_prompt(probe["steps"]),
                        {"json": segmentation_schema(probe["steps"])}, 1)
            # Reserve room for the subsequent autoregressive KV cache and other CUDA allocations.
            total = torch.cuda.get_device_properties(0).total_memory * args.memory_fraction
            if args.precision == "auto" and precision != candidates[-1] and client.last_peak + 512 * 1024**2 > total:
                print(f"{precision} leaves insufficient GPU headroom; trying the next precision", flush=True)
            else:
                client.cached_video = client.cached_metadata = client.cached_key = client.cached_features = None
                clean_cuda()
                return client, precision
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() and "cublas_status_alloc_failed" not in str(error).lower():
                raise
            print(f"{precision} memory preflight failed: {error}", flush=True)
            if precision == candidates[-1]:
                raise
        del client
        clean_cuda()
    raise RuntimeError("No usable GPU precision")


def benchmark_precisions(args, manifest):
    row = min(manifest["videos"], key=lambda item: duration_of_video(item["path"]))
    print(f"Benchmark video: {row['video_id']} (shortest duration; same input for both precisions)", flush=True)
    results = {}
    for precision in ("int8", "nf4"):
        client = None
        try:
            client = LocalClient(args.model, precision, args.boundary_tolerance)
            result = client.call(row["path"], segmentation_prompt(row["steps"]),
                                 {"json": segmentation_schema(row["steps"])}, args.benchmark_tokens, benchmark=True)
            results[precision] = {key: result[key] for key in ("input_tokens", "video_tokens", "output_tokens",
                                                                   "processing_seconds", "decode_seconds", "tokens_per_second")}
            print(f"Benchmark {precision}: {results[precision]}", flush=True)
        except torch.OutOfMemoryError as error:
            results[precision] = {"error": str(error)}
        del client
        clean_cuda()
    write_json(args.output / "speed_benchmark.json", results)


def run(args):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    print(f"GPU: {torch.cuda.get_device_name(0)}; PyTorch {torch.__version__}", flush=True)
    print(f"CUDA allocator memory limit: {args.memory_fraction:.0%} of device memory", flush=True)
    configure_gdn(args.gdn_backend)
    configure_sdpa()
    for name, digest in WEIGHT_HASHES.items():
        path = args.model / name
        if sha256(path) != digest:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
        print(f"Verified model shard {name}", flush=True)
    manifest = build_manifest(args.annotation, args.video_dir, split_root=HERE / "test_splits")
    print(f"Verified all {len(manifest['videos'])} test video paths", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest_v1.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Test manifest changed; use a new output directory")
    write_json(manifest_path, manifest)
    if args.benchmark:
        benchmark_precisions(args, manifest)
        return
    config_path = args.output / "experiment_config.json"
    saved = read_json(config_path) if config_path.exists() else None
    client, precision = choose_client(args, manifest["videos"], saved.get("precision") if saved else None)
    config = {"model": MODEL, "model_revision": REVISION, "sha256": WEIGHT_HASHES, "backend": "transformers",
              "precision": precision, "dtype": "bfloat16", "attention": "sdpa-expanded-kv", "grammar": "xgrammar/torch_native",
              "cuda_memory_fraction": args.memory_fraction, "gdn_prefill": args.gdn_backend, "gdn_recurrence": "reference",
              "fps": 1, "max_frames": client.processor.video_processor.max_frames, "cap_pixels_per_frame": True,
              "video_size": dict(client.processor.video_processor.size), "stage1_tokens": args.stage1_tokens,
              "stage2_tokens": args.stage2_tokens, "boundary_tolerance": args.boundary_tolerance, "margin_sec": 2,
              "early_invalid_stop": True, "reuse_video_features": True,
              "processing_order": "shortest-first" if args.shortest_first else "official-split-order",
              "stop_ids": client.stop_ids, "annotation_sha256": sha256(args.annotation),
              "packages": {name: importlib.metadata.version(name) for name in
                           ("torch", "transformers", "accelerate", "xgrammar", "av", "bitsandbytes", "imageio-ffmpeg")},
              "gpu": torch.cuda.get_device_name(0), "inference_source_sha256": sha256(HERE / "infer.py"),
              "local_backend_source_sha256": sha256(Path(__file__))}
    for package in ("flash-linear-attention", "fla-core", "triton-windows"):
        try:
            config["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            config["packages"][package] = None
    if saved and saved != config:
        raise ValueError("Run configuration changed; use a new output directory")
    write_json(config_path, config)
    predictions = args.output / "predictions"
    client.output_dir = predictions
    print(f"Selected {precision}; results: {args.output}", flush=True)
    order = sorted(manifest["videos"], key=lambda row: duration_of_video(row["path"])) if args.shortest_first else manifest["videos"]
    run_manifest({**manifest, "videos": order}, predictions, client, args,
                 duration_reader=duration_of_video, clip_writer=write_clip)
    if args.limit is not None and not all((predictions / row["video_id"] / "result.json").is_file() for row in manifest["videos"]):
        print("Pilot complete; full-test evaluation requires every video", flush=True)
        return
    frame_lengths = read_json(HERE / "test_splits/i3d_frame_lengths.json")["feature_frame_lengths"]
    metrics = evaluate(manifest, read_json(args.annotation), predictions, frame_lengths)
    write_json(args.output / "metrics_v1.json", metrics)
    print(json.dumps({"statuses": metrics["statuses"], "coverage": metrics["valid_stage1_fraction"],
                      "valid_subset": metrics["paper_style_stage1_valid_subset"]["mean"],
                      "all_videos": {key: value["mean"] for key, value in metrics["all_videos"].items()}}, indent=2), flush=True)
    print(f"Completed full-test evaluation: {args.output / 'metrics_v1.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PROJECT / "models/Qwen3.5-4B")
    parser.add_argument("--video-dir", type=Path, default=PROJECT / "egoper_test_rgb/trim_videos")
    parser.add_argument("--annotation", type=Path, default=Path.home() / "Downloads/annotation.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "runs/local_v1")
    parser.add_argument("--precision", choices=("auto", *FALLBACK_PRECISIONS), default="auto")
    parser.add_argument("--memory-fraction", type=float, default=0.75,
                        help="CUDA allocator limit as a fraction of total device memory")
    parser.add_argument("--gdn-backend", choices=("reference", "fla-prefill"), default="reference")
    parser.add_argument("--shortest-first", action="store_true", help="Process videos in ascending duration without changing the test set")
    parser.add_argument("--benchmark", action="store_true", help="Compare INT8 and NF4 generation throughput without scoring predictions")
    parser.add_argument("--benchmark-tokens", type=int, default=128)
    parser.add_argument("--stage1-tokens", type=int, default=8192)
    parser.add_argument("--stage2-tokens", type=int, default=512)
    parser.add_argument("--boundary-tolerance", type=float, default=2.0)
    parser.add_argument("--limit", type=int, choices=range(1, 189), metavar="1..188")
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
