#!/usr/bin/env python3
"""Generate reproducible uniform-short and mixed (80% short / 20% long) workloads."""

import argparse
import json
import random
from pathlib import Path

SHORT_TOPICS = [
    "Explain the difference between TCP and UDP in three concise bullet points.",
    "Write a Python function to check if a string is a valid palindrome, ignoring spaces.",
    "Summarize how virtual memory and page tables work in modern operating systems.",
    "What are the main trade-offs between B-trees and LSM-trees in database storage engines?",
    "Describe how attention mechanisms compute weighted representations in transformers.",
    "Give a brief example of using asyncio.gather in Python with error handling.",
    "Explain why FP16 has a smaller dynamic range than BF16.",
    "What is the difference between process-level and thread-level parallelism in Python?",
]

LONG_CONTEXT_PARAGRAPHS = [
    (
        "In distributed systems, consensus protocols such as Raft and Paxos ensure that a "
        "cluster of nodes agrees on a sequence of state machine transitions even when "
        "individual nodes crash or network partitions occur. Leader election, log replication, "
        "and safety invariants must be carefully maintained so that committed entries are "
        "never lost."
    ),
    (
        "Modern GPU architectures achieve high throughput by executing thousands of lightweight "
        "threads in parallel across streaming multiprocessors. Memory bandwidth, rather than "
        "raw arithmetic FLOPs, frequently bottlenecks autoregressive LLM decoding because each "
        "generated token requires reading the model weights and KV cache from HBM."
    ),
    (
        "Continuous batching improves LLM serving utilization by scheduling incoming requests "
        "at the iteration level rather than waiting for an entire static batch to finish. "
        "Combined with PagedAttention, which stores key-value tensors in non-contiguous "
        "virtual memory blocks, servers can significantly reduce internal fragmentation."
    ),
    (
        "Quantization reduces the memory footprint and bandwidth requirements of large language "
        "models by representing weights—and optionally activations—in lower-precision formats "
        "such as INT8 or INT4. Activation-aware weight quantization (AWQ) protects salient "
        "weight channels based on activation magnitudes to preserve downstream accuracy."
    ),
]


def make_short_prompt(rng: random.Random, idx: int) -> dict:
    topic = rng.choice(SHORT_TOPICS)
    prompt = f"[Request {idx}] {topic}"
    approx_tokens = max(16, int(len(prompt.split()) * 1.3))
    return {
        "id": f"short_{idx:04d}",
        "workload_type": "short",
        "prompt": prompt,
        "approx_input_tokens": approx_tokens,
        "max_tokens": 128,
    }


def make_long_prompt(rng: random.Random, idx: int) -> dict:
    # Build ~1024-1400 token context by sampling varied paragraphs
    num_paragraphs = rng.randint(16, 22)
    chunks = [rng.choice(LONG_CONTEXT_PARAGRAPHS) for _ in range(num_paragraphs)]
    context = "\n\n".join(chunks)
    question = rng.choice(SHORT_TOPICS)
    prompt = (
        f"[Request {idx}] Read the following technical notes carefully and then answer "
        f"the question at the end.\n\n{context}\n\nQuestion: {question}"
    )
    approx_tokens = int(len(prompt.split()) * 1.3)
    return {
        "id": f"long_{idx:04d}",
        "workload_type": "long",
        "prompt": prompt,
        "approx_input_tokens": approx_tokens,
        "max_tokens": 256,
    }


def generate_workloads(
    num_prompts: int,
    mode: str,
    seed: int,
    output_path: Path,
) -> None:
    rng = random.Random(seed)
    records = []

    for idx in range(num_prompts):
        if mode == "uniform_short":
            records.append(make_short_prompt(rng, idx))
        elif mode == "mixed":
            if rng.random() < 0.8:
                records.append(make_short_prompt(rng, idx))
            else:
                records.append(make_long_prompt(rng, idx))
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    short_count = sum(1 for r in records if r["workload_type"] == "short")
    long_count = len(records) - short_count
    print(
        f"Generated {len(records)} prompts ({short_count} short, {long_count} long) "
        f"-> {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible LLM benchmark workloads.")
    parser.add_argument("--num-prompts", type=int, default=200, help="Total prompts to generate.")
    parser.add_argument(
        "--mode",
        choices=["uniform_short", "mixed"],
        default="mixed",
        help="Workload distribution: uniform_short or mixed (80%% short / 20%% long).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/workloads.jsonl"),
        help="Output JSONL path.",
    )
    args = parser.parse_args()
    generate_workloads(args.num_prompts, args.mode, args.seed, args.output)


if __name__ == "__main__":
    main()
