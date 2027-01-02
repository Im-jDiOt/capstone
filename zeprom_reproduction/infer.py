"""Two-stage ZeProM reproduction using a vLLM Qwen3.5-4B server."""

import argparse
import json
import math
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from prepare import read_json, write_json


MODEL = "Qwen/Qwen3.5-4B"
ERRORS = ["Normal", "Error_Slip", "Error_Correction", "Error_Addition", "Error_Modification"]


class InvalidOutput(ValueError):
    pass


def step_list(steps):
    return "\n".join(f"[{index}] {step}" for index, step in enumerate(steps))


def segmentation_prompt(steps):
    return f"""Analyze this entire procedural-task video.

TASK STEPS:
{step_list(steps)}

Respond with JSON containing a list of consecutive segments. Cover the video from the beginning to the end, without gaps or overlapping intervals. Create a new interval when a different action begins. Record its start and end in seconds, describe the observed actions, objects and tools, and identify the corresponding step using its exact name. Use background for idle or unrelated activity and unexpected for a task-related action outside the step list."""


def error_prompt(steps):
    return f"""Assess the execution shown in this excerpt of a procedural video against the task steps.

TASK STEPS:
{step_list(steps)}

Mark an error only if a mistake is visible in the excerpt. Categories:
Error_Slip: accidental or imprecise execution, including spills, drops, incorrect quantities, timing or duration.
Error_Correction: undoing or repeating an action to repair an earlier mistake.
Error_Addition: an unexpected action outside the procedure.
Error_Modification: using a different object, tool, ingredient, location or method than specified.
Normal: no visible error.

Consider the actual execution and the relevant task instruction."""


def segmentation_schema(steps):
    fields = {
        "start_time_sec": {"type": "number"},
        "end_time_sec": {"type": "number"},
        "action_description": {"type": "string"},
        "matched_step": {"type": "string", "enum": steps + ["unexpected"]},
    }
    return {"type": "object", "properties": {"segments": {"type": "array", "items": object_schema(fields)}},
            "required": ["segments"], "additionalProperties": False}


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


ERROR_SCHEMA = object_schema({"execution_check": {"type": "string"}, "has_error": {"type": "boolean"},
                              "error_type": {"type": "string", "enum": ERRORS}})


class VLLM:
    def __init__(self, url, model, timeout, boolean_token_ids=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.boolean_token_ids = boolean_token_ids

    def call(self, video, prompt, structured, max_tokens, logprobs=False):
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": Path(video).resolve().as_uri()}},
                {"type": "text", "text": prompt},
            ]}],
            "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "mm_processor_kwargs": {"fps": 1, "do_sample_frames": True},
            "structured_outputs": structured,
        }
        if logprobs:
            request.update({"logprobs": True, "top_logprobs": 20})
            if self.boolean_token_ids:
                request["logprob_token_ids"] = self.boolean_token_ids
        value = urllib.request.Request(self.url, data=json.dumps(request).encode(),
                                       headers={"Content-Type": "application/json",
                                                "Authorization": "Bearer " + os.getenv("VLLM_API_KEY", "EMPTY")})
        try:
            with urllib.request.urlopen(value, timeout=self.timeout) as response:
                return json.load(response)["choices"][0]
        except urllib.error.HTTPError as error:
            # Preserve the server's diagnostic instead of counting infrastructure failures as model failures.
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"vLLM HTTP {error.code}: {detail[:2000]}") from error


def boolean_prefix_token_ids(tokenizer_dir):
    vocab = read_json(Path(tokenizer_dir) / "tokenizer.json")["model"]["vocab"]
    prefixes = {word[:index] for word in ("True", "False") for index in range(1, len(word) + 1)}
    token_ids = sorted(token_id for text, token_id in vocab.items() if text in prefixes)
    if not token_ids:
        raise ValueError("No boolean prefix tokens found in the model tokenizer")
    return token_ids


def parse_json(choice):
    if choice.get("finish_reason") != "stop":
        raise InvalidOutput(choice.get("invalid_reason") or f"Generation finish reason {choice.get('finish_reason')!r}")
    try:
        return json.loads(choice["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise InvalidOutput("Malformed JSON output") from error


def validate_segment(item, duration, allowed, cursor, tolerance):
    """Check one completed segment independently of any later generated segments."""
    try:
        start = float(item["start_time_sec"])
        end = float(item["end_time_sec"])
        step = item["matched_step"]
        description = item["action_description"]
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidOutput("Invalid segment fields") from error
    if not all(map(math.isfinite, (start, end))) or end <= start or end <= cursor:
        raise InvalidOutput("Repeated or non-increasing segment timestamp")
    if abs(start - cursor) > tolerance or end > duration + tolerance:
        raise InvalidOutput("Segment gap, overlap or out-of-range timestamp")
    if step not in allowed or not isinstance(description, str):
        raise InvalidOutput("Invalid matched step or description")
    end = min(end, duration)
    if end <= cursor:
        raise InvalidOutput("Segment outside the video")
    return {"start": cursor, "end": end, "step": step, "description": description,
            "raw_start": start, "raw_end": item["end_time_sec"]}


def validate_segmentation(choice, duration, steps, tolerance=2.0):
    """Reject truncated/repeated or unusable output; tolerate small timestamp rounding."""
    result = parse_json(choice)
    if not isinstance(result, dict) or not isinstance(result.get("segments"), list) or not result["segments"]:
        raise InvalidOutput("Missing segments")
    allowed = set(steps) | {"unexpected"}
    segments = []
    cursor = 0.0
    for item in result["segments"]:
        segment = validate_segment(item, duration, allowed, cursor, tolerance)
        segments.append(segment)
        cursor = segment["end"]
    if abs(duration - cursor) > tolerance:
        raise InvalidOutput("Segmentation does not reach video end")
    segments[-1]["end"] = duration
    return segments


def boolean_probability(choice):
    """Sum probability mass of first-token variants that can lead to True or False."""
    try:
        first = choice["logprobs"]["content"][0]
        alternatives = {item["token"]: item["logprob"] for item in first["top_logprobs"]}
        alternatives[first["token"]] = first["logprob"]
    except (KeyError, IndexError, TypeError) as error:
        raise InvalidOutput("Missing boolean logprobs") from error
    probabilities = {"true": [], "false": []}
    for token, logprob in alternatives.items():
        prefix = token.strip().casefold()
        for word in probabilities:
            if prefix and word.startswith(prefix):
                if isinstance(logprob, (int, float)) and math.isfinite(logprob):
                    probabilities[word].append(logprob)
    if not all(probabilities.values()):
        raise InvalidOutput("Boolean alternatives absent from returned token probabilities")
    maximum = max(max(values) for values in probabilities.values())
    mass = {word: sum(math.exp(value - maximum) for value in values)
            for word, values in probabilities.items()}
    return mass["true"] / sum(mass.values())


def duration_of(path):
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)]
    duration = float(json.loads(subprocess.check_output(command))["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {path}")
    return duration


def format_duration(seconds):
    hours, remainder = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m {seconds:02d}s"


def make_clip(video, start, end, output):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-i", str(video),
                    "-t", str(end - start), "-map", "0:v:0", "-an", "-c:v", "libx264", "-crf", "18",
                    "-preset", "veryfast", str(output)], check=True)


def run_video(row, out, client, args, *, duration_reader=duration_of, clip_writer=make_clip):
    out.mkdir(parents=True, exist_ok=True)
    target = out / "result.json"
    if target.exists():
        return read_json(target)

    stage1_path = out / "stage1.json"
    video = Path(row["path"])
    duration = duration_reader(video)
    steps = row["steps"]
    base = {"task": row["task"], "video_id": row["video_id"], "duration": duration}
    if stage1_path.exists():
        stage1 = read_json(stage1_path)
    else:
        print(f"  {row['video_id']}: Stage 1 ({duration:.0f}s)", flush=True)
        stage1 = client.call(video, segmentation_prompt(steps), {"json": segmentation_schema(steps)},
                             args.stage1_tokens)
        write_json(stage1_path, stage1)
        (out / "stage1_partial.json").unlink(missing_ok=True)
    try:
        segments = validate_segmentation(stage1, duration, steps, args.boundary_tolerance)
    except InvalidOutput as error:
        result = {**base, "status": "stage1_failed", "reason": str(error), "segments": []}
        write_json(target, result)
        return result

    clip = out / "clip.mp4"
    prompt = error_prompt(steps)
    detections = []
    failures = []
    stage2_start = time.monotonic()
    new_segments = 0
    print(f"  {row['video_id']}: Stage 2 ({len(segments)} segments)", flush=True)
    for index, segment in enumerate(segments):
        checkpoint = out / f"segment_{index:04d}.json"
        if checkpoint.exists():
            detections.append(read_json(checkpoint))
            if detections[-1].get("status") == "stage2_failed":
                failures.append(index)
            continue
        clip_writer(video, max(0, segment["start"] - 2), min(duration, segment["end"] + 2), clip)
        explanation = client.call(clip, prompt + "\nReturn JSON, first explaining the evidence in 1–2 sentences, then deciding has_error and error_type.",
                                  {"json": ERROR_SCHEMA}, args.stage2_tokens)
        direct = client.call(clip, prompt + "\nDoes the clip contain a mistake? Answer only True or False.",
                             {"choice": ["True", "False"]}, 8, logprobs=True)
        write_json(out / f"segment_{index:04d}_raw.json", {"explanation": explanation, "direct": direct})
        try:
            decision = parse_json(explanation)
            if not isinstance(decision, dict) or type(decision.get("has_error")) is not bool:
                raise InvalidOutput("Missing boolean error decision")
            probability = boolean_probability(direct)
            detection = {**segment, "status": "ok", "decision": decision["has_error"],
                         "error_type": decision.get("error_type"), "explanation": decision.get("execution_check"),
                         "probability": probability, "score": (int(decision["has_error"]) + probability) / 2}
        except InvalidOutput as error:
            detection = {**segment, "status": "stage2_failed", "reason": str(error)}
            failures.append(index)
        write_json(checkpoint, detection)
        detections.append(detection)
        new_segments += 1
        if (index + 1) % 10 == 0 or index + 1 == len(segments):
            remaining = sum(not (out / f"segment_{j:04d}.json").is_file()
                            for j in range(index + 1, len(segments)))
            eta = (time.monotonic() - stage2_start) / new_segments * remaining
            print(f"    {index + 1}/{len(segments)} segments, {len(failures)} failed | "
                  f"segment ETA {format_duration(eta)}", flush=True)
    clip.unlink(missing_ok=True)
    result = {**base, "status": "stage2_failed" if failures else "ok", "failed_segments": failures,
              "segments": detections}
    write_json(target, result)
    return result


def run_manifest(manifest, output, client, args, *, duration_reader=duration_of, clip_writer=make_clip):
    rows = manifest["videos"][:args.limit]
    remaining = 0
    timed = 0
    total_seconds = 0.0
    for row in rows:
        path = output / row["video_id"] / "result.json"
        if not path.exists():
            remaining += 1
            continue
        elapsed = read_json(path).get("processing_seconds")
        if isinstance(elapsed, (int, float)) and elapsed > 0:
            timed += 1
            total_seconds += elapsed
    print(f"Starting with {len(rows) - remaining}/{len(rows)} completed videos", flush=True)
    for row in rows:
        directory = output / row["video_id"]
        result_path = directory / "result.json"
        if result_path.exists():
            continue
        start = time.monotonic()
        result = run_video(row, directory, client, args,
                           duration_reader=duration_reader, clip_writer=clip_writer)
        elapsed = time.monotonic() - start
        result["processing_seconds"] = elapsed
        write_json(result_path, result)
        remaining -= 1
        timed += 1
        total_seconds += elapsed
        eta = total_seconds / timed * remaining
        print(f"[{len(rows) - remaining}/{len(rows)}] {row['video_id']} {result['status']} | "
              f"video time {format_duration(elapsed)} | ETA {format_duration(eta)} "
              f"(based on {timed} completed videos)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--tokenizer-dir", help="Local Qwen tokenizer for explicit boolean-prefix logprob retrieval")
    parser.add_argument("--stage1-tokens", type=int, default=8192)
    parser.add_argument("--stage2-tokens", type=int, default=512)
    parser.add_argument("--boundary-tolerance", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--limit", type=int, help="Pilot videos only; whole-test scoring requires all results")
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    output = Path(args.output).resolve()
    prefix_ids = boolean_prefix_token_ids(args.tokenizer_dir) if args.tokenizer_dir else None
    config = {"model": args.model, "stage1_tokens": args.stage1_tokens, "stage2_tokens": args.stage2_tokens,
              "boundary_tolerance": args.boundary_tolerance, "fps": 1, "margin_sec": 2,
              "annotation_version": manifest.get("annotation_version", "v1"),
              "videos": manifest["videos"], "boolean_prefix_token_ids": prefix_ids}
    config_file = output / "run_config.json"
    if config_file.exists() and read_json(config_file) != config:
        raise ValueError("Run settings changed; choose a new output directory")
    write_json(config_file, config)
    client = VLLM(args.base_url, args.model, args.timeout, prefix_ids)
    run_manifest(manifest, output, client, args)


if __name__ == "__main__":
    main()
