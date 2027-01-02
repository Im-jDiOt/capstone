# Qwen3.5-4B ZeProM reproduction

## Experiment protocol

Compare the paper's stage-1-valid subset with a full official EgoPER test run. The same predictions are reused for both evaluations; only the evaluation population and the treatment of missing predictions differ.

| Paper Table 5 reference | Value |
|---|---:|
| Valid stage-1 output | 172 / 188 |
| EDA (v1) | 74.8% |
| AUC (v1) | 66.4% |
| AP (v1) | 38.0% |
| ED F1@0.5 (v2) | 32.7% |

For the primary full-test result, an invalid video or segment produces no mistake alarm. The sensitivity analysis assigns a constant score of 0.5 (uncertain) and 1 (alarm) to those failed intervals. These are fixed before inference and do not use ground-truth labels to select a policy. Missing results from an unfinished or interrupted run are never accepted as model failures.

Record the valid-output rate, total inference completion rate, IDs of failures, failure reasons, valid-subset metrics, and full-test metrics. Do not average AUC with failure rate: AUC must be recomputed from the full prediction and target arrays.

## Current data and environment

- Local `Downloads/annotation.json` and `EgoPER.zip` contain the same original annotations and 389 I3D feature arrays. See `data_audit.json` for verified counts, task step lists, and all feature lengths.
- All 188 official EgoPER test RGB videos are available locally in `egoper_test_rgb/trim_videos/`. The 28 ZIP archives and extracted files passed CRC verification and the IDs match the recovered official split exactly. See `test_splits/SOURCE.md`. The original labels still require GTG2Vid's separate refined v2 step labels for the v2 experiment.
- The author's [ZeProM repository](https://github.com/serdarozsoy/ZeProM) currently contains only its README. The implementation here follows the published method; exact reproduction of the original settings remains pending.
- Locally available: Windows, RTX 5070 Ti Laptop (12 GB), CUDA-enabled PyTorch and Transformers in the `ai` conda environment. The local launcher uses PyAV, bundled FFmpeg, Transformers, and XGrammar to share the same two-stage inference and scoring code as the Linux vLLM launcher. The school Astrago workload requires a functioning GPU assignment before starting its run.

Local checks passed: `python -B smoke_test.py` (four regression tests with synthetic inference outputs), rasterization of all 389 annotated videos using their actual I3D lengths, and agreement of exact AUC/AP with scikit-learn on 20 randomized tied-score examples. The local full-test metrics are written after all 188 video inference records exist.

## Inputs required from the EgoPER dataset maintainer

The [official dataset repository](https://github.com/robert80203/EgoPER_official#preparation) requires contacting `lee.shih@northeastern.edu`. Request the RGB video archives for all five tasks, their official `test.txt` files, and the [GTG2Vid](https://github.com/robert80203/GTG2Vid) refined EgoPER v2 labels (`action2idx.json` and each task's `refined_label_v3/`). An official data request requires the researcher's name, affiliation, advisor, position, email and purpose. The files are required to run the actual benchmark.

Example layout (folder names can vary, but the test file must be inside the corresponding task folder):

```text
EgoPER/
  annotation.json
  coffee/
    test.txt
    videos/<video_id>.mp4
    refined_label_v3/<video_id>.txt
  oatmeal/ ...
  pinwheels/ ...
  quesadilla/ ...
  tea/ ...
  action2idx.json
```

## Launch the benchmark

### Windows local GPU

The local launcher verifies the pinned model shard hashes, all 188 RGB inputs and original annotation. Install the supplementary dependencies in the selected CUDA-enabled Python environment, or install them in a project-local target directory and set `PYTHONPATH` as below.

```powershell
conda activate ai
python -m pip install --target .venv_local_deps --no-deps av==17.1.0 imageio-ffmpeg==0.8.2 xgrammar==0.2.9 bitsandbytes==0.51.0 apache-tvm-ffi==0.1.16 pydantic==2.14.4 pydantic-core==2.50.5 annotated-types==0.8.0 typing-inspection==0.4.5
$env:PYTHONPATH = Join-Path (Get-Location) '.venv_local_deps'
python -u zeprom_reproduction/run_local.py
```

The launcher tries BF16 first using a high-token video selected by metadata, then 8-bit or 4-bit NF4 if GPU memory is insufficient. The selected precision is fixed for the entire run and recorded in `runs/local_v1/experiment_config.json`. The local benchmark preserves the shared prompts, JSON output schemas, one-fps sampling request, two-second context margin, raw boolean-token confidence and all-video failure policies. Transformers, the PyAV decoder and any quantization are implementation differences from the paper's vLLM/GPU environment. `--limit 2` performs a pilot; the default evaluates all 188. Raw outputs and the final metrics are written under `runs/local_v1/` and interrupted runs can resume with the same configuration.

The RTX 5070 Ti 12 GB run uses the following locally tested faster Gated DeltaNet prefill and NF4 settings. Windows CUDA SDPA uses explicit KV-head expansion to select its memory-efficient kernel, while autoregressive Gated DeltaNet updates use the reference PyTorch implementation. The default `--memory-fraction 0.75` limits the CUDA allocator's memory usage.

```powershell
python -m pip install --target .venv_local_deps --no-deps triton-windows==3.6.0.post26 flash-linear-attention==0.6.2 fla-core==0.6.2 einops==0.8.2
$env:PYTHONPATH = Join-Path (Get-Location) '.venv_local_deps'
$env:CUDA_PATH = Join-Path $env:PYTHONPATH 'triton\backends\nvidia'
$env:CC = Join-Path $env:PYTHONPATH 'triton\runtime\tcc\tcc.exe'
$env:TRITON_CACHE_DIR = Join-Path (Get-Location) 'runs\local_v1\triton_cache'
python -u zeprom_reproduction/run_local.py --precision nf4 --gdn-backend fla-prefill --memory-fraction 0.75 --shortest-first
```

These parameters must be kept when resuming this run. The kernel and quantization choices are recorded separately from the paper-style Astrago run. A same-video 96-token benchmark (`--benchmark --benchmark-tokens 96 --output runs/local_v1_speed`) measured 4.12 output tokens/s for INT8 and 11.12 output tokens/s for NF4, with peak reservations of 8.03 and 5.53 GiB respectively. The faster NF4 run uses the same official checkpoint and the full 188-video manifest. It processes shorter videos first, reuses the identical vision features for both Stage 2 calls, and logs partial Stage 1 text every 128 tokens. Generation stops early only when a fully generated segment is already irreversibly invalid under the unchanged final segmentation validator. The 8192-token Stage 1 maximum is retained.

### Astrago quick start

For a checkout at `/data/local/datasets/capstone`, with the RGB videos and the downloaded pinned model at their existing NFS paths:

```bash
cd /data/local/datasets/capstone
git pull --ff-only
python3 zeprom_reproduction/run_astrago.py --check
python3 zeprom_reproduction/run_astrago.py --background
tail -f runs/astrago_v1/run.log
```

Install FFmpeg (`apt-get install -y ffmpeg`) and a Qwen3.5-compatible vLLM (`python3 -m pip install vllm`) if those tools are missing. `--check` verifies the original annotation, 188 video paths, local model files, and required tools before any inference. The original `annotation.json` must be available inside `/data/local/datasets/egoper`; `--annotation` can override that location. The launcher loads the bundled `test_splits/i3d_frame_lengths.json` for the exact 188 I3D feature lengths; a local `data_audit.json` or `--feature-audit` can override it.

The launcher starts a local vLLM API, saves stage 1 and stage 2 outputs, shuts down its own API after inference, and evaluates the full 188-video run. Re-running the same command resumes completed work with the same saved settings. A two-video pilot is available with `--limit 2`; it does not emit full-test scores. The output directory is `runs/astrago_v1/`, with `metrics_v1.json` after completion, `predictions/` for raw and parsed per-video outputs, and `vllm.log` for server diagnostics. The background process persists when exiting a terminal as long as the Astrago workload itself remains running.

This path implements the original-annotation EgoPER-v1 experiment. The refined EgoPER-v2 F1 requires the separate refined labels and step list described below. Server startup/inference have not yet been verified on Astrago. Recent vLLM builds support the explicit token-ID logprob parameter used to retrieve the first-token prefixes for the binary decision.

### Manual configuration

Run inference on the Linux GPU machine with Python 3.10+, FFmpeg and a vLLM version supporting Qwen3.5 and structured output. Point `--allowed-local-media-path` to a directory containing the dataset and run output clips. The server and inference script need to share the filesystem. Keep the endpoint local to the machine and save package versions, model revision and server launch settings with the final run. The following launch is a starting configuration to validate in the pilot, rather than an observed working deployment:

```bash
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --dtype bfloat16 \
  --structured-outputs-config.backend xgrammar \
  --media-io-kwargs '{"video":{"num_frames":-1}}' \
  --trust-request-mm-kwargs --allowed-local-media-path /path/to/experiment
```

Create a manifest with the recovered split. If the RGB directory contains a flat collection of videos, pass `--split-root test_splits` to use the task-specific test lists included here. The script refuses any split other than 188 unique videos and refuses missing RGB inputs.

```bash
python prepare.py --annotation EgoPER/annotation.json --dataset-root EgoPER --output manifest_v1.json
python infer.py --manifest manifest_v1.json --output runs/v1 --limit 2
python infer.py --manifest manifest_v1.json --output runs/v1
```

The second call resumes the pilot without repeating completed results. The model consumes only RGB video and the task's step list, never the ground-truth segments or error labels. It generates a segmentation, then examines each predicted interval with two seconds of context at either edge. Each interval gets an explanation-first decision and an independent binary-token confidence, combined as `0.5 * decision + 0.5 * probability`. Raw model output is preserved for failure analysis.

Copy the manifest and run results (no raw video needed for scoring) back to the laptop for CPU evaluation:

```powershell
python evaluate.py --manifest manifest_v1.json --annotation "C:\Users\HELIOS\Downloads\annotation.json" --feature-audit data_audit.json --results runs/v1 --output metrics_v1.json
```

The v2 experiment uses the refined step names, requiring a separate inference run:

```bash
python prepare.py --annotation EgoPER/annotation.json --dataset-root EgoPER --refined-actions EgoPER/action2idx.json --output manifest_v2.json
python infer.py --manifest manifest_v2.json --output runs/v2
python evaluate_v2.py --manifest manifest_v2.json --refined-root EgoPER --results runs/v2 --output metrics_v2.json
```

## Reproduction boundaries

- Stage 1 and stage 2 prompts are reconstructed from the paper's description; the author's exact source, generation-length limit and invalid-output classifier are unavailable. The default 8192-token Stage 1 limit, 512-token Stage 2 limit and two-second boundary tolerance are explicit provisional choices. Record any changes before the benchmark; do not tune them against the reported test scores.
- FPS and temporal margin follow the paper. The video processor uses the installed Qwen default visual budget; verify that it is the documented 12,288 tokens before the pilot. The default 768-frame cap is also processor-dependent.
- The implementation uses the structured `True`/`False` choice and first-token alternatives supplied by vLLM. If either probability cannot be obtained, that segment is labeled as a Stage 2 output failure. Verify the token probability behavior on the actual server.
- The v1 evaluator implements AEM-style 40-threshold ROC and EDA, with the original I3D lengths and no predicted-background suppression. It additionally computes exact tied-score AUC and standard average precision; the paper does not specify its AP implementation in detail. Compare both AUC versions during reproduction. The v2 evaluator follows GTG2Vid's binary-run matching and uses half-open intervals. Metric parity against the authors' saved test predictions has not been established.
- The `no_alarm` policy treats failed intervals as normal predictions at the fixed decision point; thus normal GT frames may still be correct and erroneous GT frames become false negatives. This is the operational behavior of a detector that emits no alarm. The `neutral` and `always_alarm` policies are reported solely for sensitivity.

## References

- [ZeProM v2 paper, Table 5, Sections 3 and 5, Supplement S1–S5 and S8](https://arxiv.org/html/2606.21579v2)
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)
- [vLLM multimodal input documentation](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)
- [vLLM structured outputs documentation](https://docs.vllm.ai/en/stable/features/structured_outputs/)
- [AEM metric implementation](https://github.com/WenliangGuo/AEM/blob/master/metric.py)
- [GTG2Vid metric implementation](https://github.com/robert80203/GTG2Vid/blob/main/utils/metrics.py)
