#!/usr/bin/env python3
"""Async OpenAI-compatible streaming benchmark client with dry-run support."""

import argparse
import asyncio
import csv
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import aiohttp
import numpy as np


@dataclass
class RequestResult:
    request_id: str
    workload_type: str
    concurrency: int
    approx_input_tokens: int
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    e2e_s: float
    success: bool
    error: str = ""


def load_workloads(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


async def scrape_vllm_metrics(
    session: aiohttp.ClientSession,
    metrics_url: str,
    samples: list[dict],
    stop_event: asyncio.Event,
    interval_s: float = 1.0,
) -> None:
    patterns = {
        "gpu_cache_usage_perc": re.compile(r"^vllm:gpu_cache_usage_perc\{.*?\}\s+([0-9.eE+-]+)", re.M),
        "num_requests_waiting": re.compile(r"^vllm:num_requests_waiting\{.*?\}\s+([0-9.eE+-]+)", re.M),
        "num_preemptions_total": re.compile(r"^vllm:num_preemptions_total\{.*?\}\s+([0-9.eE+-]+)", re.M),
    }
    while not stop_event.is_set():
        try:
            async with session.get(metrics_url, timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    sample = {"timestamp": time.time()}
                    for key, pat in patterns.items():
                        m = pat.search(text)
                        sample[key] = float(m.group(1)) if m else None
                    samples.append(sample)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
        except asyncio.TimeoutError:
            pass


async def send_dry_run_request(
    item: dict,
    concurrency: int,
    rng: random.Random,
) -> RequestResult:
    t_start = time.perf_counter()
    # Simulate queueing + prefill latency scaling with concurrency and prompt length
    prefill_ms = 25.0 + (item["approx_input_tokens"] * 0.04) + (concurrency * 2.5) + rng.uniform(0, 10)
    await asyncio.sleep(prefill_ms / 1000.0)
    t_first = time.perf_counter()

    out_tokens = min(item["max_tokens"], rng.randint(48, item["max_tokens"]))
    per_token_s = (12.0 + concurrency * 0.8) / 1000.0
    # Sleep in chunks to keep event loop responsive
    await asyncio.sleep(per_token_s * max(out_tokens - 1, 1))
    t_end = time.perf_counter()

    ttft_ms = (t_first - t_start) * 1000.0
    tpot_ms = ((t_end - t_first) * 1000.0) / max(out_tokens - 1, 1)
    return RequestResult(
        request_id=item["id"],
        workload_type=item["workload_type"],
        concurrency=concurrency,
        approx_input_tokens=item["approx_input_tokens"],
        output_tokens=out_tokens,
        ttft_ms=round(ttft_ms, 3),
        tpot_ms=round(tpot_ms, 3),
        e2e_s=round(t_end - t_start, 4),
        success=True,
    )


async def send_streaming_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    item: dict,
    concurrency: int,
) -> RequestResult:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": item["max_tokens"],
        "temperature": 0.0,
        "stream": True,
    }
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    output_tokens = 0

    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                return RequestResult(
                    request_id=item["id"],
                    workload_type=item["workload_type"],
                    concurrency=concurrency,
                    approx_input_tokens=item["approx_input_tokens"],
                    output_tokens=0,
                    ttft_ms=0.0,
                    tpot_ms=0.0,
                    e2e_s=round(time.perf_counter() - t_start, 4),
                    success=False,
                    error=f"HTTP {resp.status}: {body[:200]}",
                )

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    output_tokens += 1

        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end
        ttft_ms = (t_first - t_start) * 1000.0
        tpot_ms = ((t_end - t_first) * 1000.0) / max(output_tokens - 1, 1)
        return RequestResult(
            request_id=item["id"],
            workload_type=item["workload_type"],
            concurrency=concurrency,
            approx_input_tokens=item["approx_input_tokens"],
            output_tokens=output_tokens,
            ttft_ms=round(ttft_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            e2e_s=round(t_end - t_start, 4),
            success=True,
        )
    except Exception as exc:
        return RequestResult(
            request_id=item["id"],
            workload_type=item["workload_type"],
            concurrency=concurrency,
            approx_input_tokens=item["approx_input_tokens"],
            output_tokens=output_tokens,
            ttft_ms=0.0,
            tpot_ms=0.0,
            e2e_s=round(time.perf_counter() - t_start, 4),
            success=False,
            error=str(exc),
        )


async def run_concurrency_level(
    workloads: list[dict],
    concurrency: int,
    num_requests: int,
    base_url: str,
    model: str,
    dry_run: bool,
    scrape_metrics: bool,
    metrics_url: str,
    seed: int,
) -> tuple[list[RequestResult], dict]:
    rng = random.Random(seed + concurrency)
    selected = [workloads[i % len(workloads)] for i in range(num_requests)]
    semaphore = asyncio.Semaphore(concurrency)

    metrics_samples: list[dict] = []
    stop_event = asyncio.Event()

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300.0)) as session:
        scraper_task = None
        if scrape_metrics and not dry_run:
            scraper_task = asyncio.create_task(
                scrape_vllm_metrics(session, metrics_url, metrics_samples, stop_event)
            )

        async def bounded_task(item: dict) -> RequestResult:
            async with semaphore:
                if dry_run:
                    return await send_dry_run_request(item, concurrency, rng)
                return await send_streaming_request(session, base_url, model, item, concurrency)

        t_wall_start = time.perf_counter()
        results = await asyncio.gather(*(bounded_task(item) for item in selected))
        wall_s = time.perf_counter() - t_wall_start

        if scraper_task is not None:
            stop_event.set()
            await scraper_task

    ok = [r for r in results if r.success]
    total_out_tokens = sum(r.output_tokens for r in ok)
    ttfts = [r.ttft_ms for r in ok] or [0.0]
    tpots = [r.tpot_ms for r in ok] or [0.0]
    e2es = [r.e2e_s for r in ok] or [0.0]

    summary = {
        "concurrency": concurrency,
        "num_requests": num_requests,
        "num_success": len(ok),
        "num_failed": len(results) - len(ok),
        "wall_clock_s": round(wall_s, 4),
        "total_output_tokens": total_out_tokens,
        "throughput_tok_s": round(total_out_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
        "ttft_p99_ms": round(float(np.percentile(ttfts, 99)), 2),
        "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
        "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2),
        "e2e_p50_s": round(float(np.percentile(e2es, 50)), 3),
        "e2e_p95_s": round(float(np.percentile(e2es, 95)), 3),
        "vllm_metrics_samples": len(metrics_samples),
    }
    return results, summary


async def main_async(args: argparse.Namespace) -> None:
    workloads = load_workloads(args.workloads)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Warmup
    if args.warmup > 0:
        print(f"Running {args.warmup} warmup requests...")
        await run_concurrency_level(
            workloads=workloads,
            concurrency=1,
            num_requests=args.warmup,
            base_url=args.base_url,
            model=args.model,
            dry_run=args.dry_run,
            scrape_metrics=False,
            metrics_url=args.metrics_url,
            seed=args.seed,
        )

    all_summaries = []
    for c in args.concurrency:
        num_reqs = c * args.num_requests_multiplier
        print(f"Benchmarking concurrency={c}, num_requests={num_reqs}...")
        results, summary = await run_concurrency_level(
            workloads=workloads,
            concurrency=c,
            num_requests=num_reqs,
            base_url=args.base_url,
            model=args.model,
            dry_run=args.dry_run,
            scrape_metrics=args.scrape_metrics,
            metrics_url=args.metrics_url,
            seed=args.seed,
        )
        all_summaries.append(summary)
        print(
            f"  -> throughput={summary['throughput_tok_s']} tok/s | "
            f"TTFT p50={summary['ttft_p50_ms']}ms p95={summary['ttft_p95_ms']}ms | "
            f"TPOT p50={summary['tpot_p50_ms']}ms"
        )

        csv_path = args.output_dir / f"{args.config_name}_c{c}_requests.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))

    summary_path = args.output_dir / f"{args.config_name}_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config_name": args.config_name,
                "model": args.model,
                "dry_run": args.dry_run,
                "summaries": all_summaries,
            },
            f,
            indent=2,
        )
    print(f"Saved summary -> {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Async OpenAI-compatible streaming benchmark client.")
    parser.add_argument("--config-name", required=True, help="Label for this run (e.g., vllm_fp16).")
    parser.add_argument("--base-url", default="http://localhost:8000", help="OpenAI-compatible server URL.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Model name.")
    parser.add_argument("--workloads", type=Path, default=Path("configs/workloads.jsonl"))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--num-requests-multiplier", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw_runs"))
    parser.add_argument("--scrape-metrics", action="store_true", help="Scrape vLLM /metrics endpoint.")
    parser.add_argument("--metrics-url", default="http://localhost:8000/metrics")
    parser.add_argument("--dry-run", action="store_true", help="Simulate streaming locally without a GPU server.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
