#!/usr/bin/env python3
"""Baseline Hugging Face PyTorch FP16 & INT4 (bitsandbytes NF4) benchmark runner."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_workloads(path: Path, limit: int) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return items[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hugging Face PyTorch FP16 or INT4.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--quant", choices=["fp16", "int4"], default="fp16")
    parser.add_argument("--workloads", type=Path, default=Path("configs/workloads.jsonl"))
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw_runs"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for bench_pytorch.py.")

    config_name = f"hf_{args.quant}"
    print(f"Loading {args.model} ({args.quant})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    load_kwargs = {"device_map": "auto"}
    if args.quant == "int4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    workloads = load_workloads(args.workloads, args.num_requests + args.warmup)
    warmup_items = workloads[: args.warmup]
    bench_items = workloads[args.warmup : args.warmup + args.num_requests]

    def run_one(item: dict) -> tuple[int, float]:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to("cuda")
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize()
        start_ev.record()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=item["max_tokens"],
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        end_ev.record()
        torch.cuda.synchronize()

        elapsed_s = start_ev.elapsed_time(end_ev) / 1000.0
        out_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])
        return max(out_tokens, 1), elapsed_s

    print(f"Running {len(warmup_items)} warmup requests...")
    for item in warmup_items:
        run_one(item)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total_tokens = 0
    t_wall_start = time.perf_counter()

    for item in bench_items:
        out_tokens, e2e_s = run_one(item)
        total_tokens += out_tokens
        tpot_ms = (e2e_s * 1000.0) / max(out_tokens, 1)
        rows.append(
            {
                "request_id": item["id"],
                "workload_type": item["workload_type"],
                "concurrency": 1,
                "approx_input_tokens": item["approx_input_tokens"],
                "output_tokens": out_tokens,
                "ttft_ms": 0.0,  # Non-streaming baseline
                "tpot_ms": round(tpot_ms, 3),
                "e2e_s": round(e2e_s, 4),
                "success": True,
                "error": "",
            }
        )

    wall_s = time.perf_counter() - t_wall_start
    csv_path = args.output_dir / f"{config_name}_c1_requests.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    e2es = [r["e2e_s"] for r in rows]
    tpots = [r["tpot_ms"] for r in rows]
    summary = {
        "config_name": config_name,
        "model": args.model,
        "dry_run": False,
        "summaries": [
            {
                "concurrency": 1,
                "num_requests": len(rows),
                "num_success": len(rows),
                "num_failed": 0,
                "wall_clock_s": round(wall_s, 4),
                "total_output_tokens": total_tokens,
                "throughput_tok_s": round(total_tokens / wall_s, 2) if wall_s > 0 else 0.0,
                "ttft_p50_ms": 0.0,
                "ttft_p95_ms": 0.0,
                "ttft_p99_ms": 0.0,
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
                "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2),
                "e2e_p50_s": round(float(np.percentile(e2es, 50)), 3),
                "e2e_p95_s": round(float(np.percentile(e2es, 95)), 3),
            }
        ],
    }

    summary_path = args.output_dir / f"{config_name}_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {config_name} summary -> {summary_path} ({summary['summaries'][0]['throughput_tok_s']} tok/s)")


if __name__ == "__main__":
    main()
