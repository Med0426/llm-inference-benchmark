# llm-inference-benchmark

Reproducible, single-GPU LLM inference benchmark comparing Hugging Face PyTorch (`FP16`, `INT4` NF4) against `vLLM` (`FP16`, `INT4` AWQ, and `--enable-chunked-prefill`) on the exact same hardware and workload.

## Architecture (6-Block Pipeline)

1. **Workload Generation** (`src/generate_workloads.py`): Deterministic `uniform_short` and `mixed` (80% short / 20% long) prompt sets.
2. **Hardware Profiling** (`src/record_hardware.py`, `src/monitor_gpu.py`): Captures GPU/CUDA/driver versions and logs VRAM, utilization, and power every 500ms.
3. **Baseline PyTorch** (`src/bench_pytorch.py`): HF `FP16` (Config A) and `bitsandbytes` `INT4` NF4 (Config B) with CUDA warmup and `torch.cuda.Event` timing.
4. **vLLM Serving** (`src/serve_vllm.sh`): OpenAI-compatible server for `FP16` (Config C), `INT4` AWQ (Config D), and `--enable-chunked-prefill` (Config E).
5. **Async Streaming Client** (`src/bench_client.py`): Measures TTFT (p50/p95/p99), TPOT (p50/p95), E2E latency, system throughput, and optional vLLM `/metrics` scraping.
6. **Quality & Visualization** (`src/eval_quality.sh`, `src/plot_results.py`): `lm-eval` (`hellaswag`, `gsm8k`) and comparison plots.

## Measured Results (Placeholder — Populate After Running on GPU)

> **Note:** No numbers are fabricated or hardcoded. Run the benchmark on your target GPU and fill in the measured values from `results/raw_runs/*_summary.json`.

| Config | Engine / Precision | Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A** | HF PyTorch FP16 | 1 | *TBD* | *N/A* | *N/A* | *TBD* | *TBD* |
| **Config B** | HF PyTorch INT4 (NF4) | 1 | *TBD* | *N/A* | *N/A* | *TBD* | *TBD* |
| **Config C** | vLLM FP16 | 16 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Config D** | vLLM INT4 (AWQ) | 16 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Config E** | vLLM + Chunked Prefill | 16 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## Quickstart: Free Google Colab (T4 16 GB)

1. Open a Colab notebook with **Runtime → Change runtime type → T4 GPU**.
2. Clone the repo and install GPU dependencies:
   ```bash
   git clone <your-repo-url> llm-inference-benchmark
   cd llm-inference-benchmark
   pip install -r requirements-gpu.txt
   ```
3. Record hardware & generate workloads:
   ```bash
   python3 src/record_hardware.py
   python3 src/generate_workloads.py --num-prompts 200 --mode mixed --seed 42
   ```
4. Run Config A & B (PyTorch baselines):
   ```bash
   python3 src/bench_pytorch.py --model Qwen/Qwen2.5-3B-Instruct --quant fp16
   python3 src/bench_pytorch.py --model Qwen/Qwen2.5-3B-Instruct --quant int4
   ```
5. Run Config C (vLLM FP16) in background, then benchmark:
   ```bash
   MODEL=Qwen/Qwen2.5-3B-Instruct MODE=fp16 bash src/serve_vllm.sh > vllm.log 2>&1 &
   # Wait until server is ready, then:
   python3 src/bench_client.py --config-name vllm_fp16 --concurrency 1 4 16 32 --scrape-metrics
   ```
6. Generate plots:
   ```bash
   python3 src/plot_results.py
   ```
