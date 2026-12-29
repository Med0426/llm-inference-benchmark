#!/usr/bin/env python3
"""Plot throughput vs concurrency and TTFT p95 comparison from raw_runs summaries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_summaries(input_dir: Path) -> list[dict]:
    files = sorted(input_dir.glob("*_summary.json"))
    if not files:
        raise FileNotFoundError(f"No *_summary.json files found in {input_dir}")
    runs = []
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def plot_throughput(runs: list[dict], out_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for run in runs:
        label = run["config_name"]
        xs = [s["concurrency"] for s in run["summaries"]]
        ys = [s["throughput_tok_s"] for s in run["summaries"]]
        plt.plot(xs, ys, marker="o", linewidth=2, label=label)

    plt.title("System Throughput vs. Concurrency")
    plt.xlabel("Concurrency (simultaneous requests)")
    plt.ylabel("Output Throughput (tokens / sec)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved plot -> {out_path}")


def plot_ttft_p95(runs: list[dict], out_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for run in runs:
        label = run["config_name"]
        xs = [s["concurrency"] for s in run["summaries"]]
        ys = [s["ttft_p95_ms"] for s in run["summaries"]]
        plt.plot(xs, ys, marker="s", linewidth=2, label=label)

    plt.title("Time to First Token (TTFT p95) vs. Concurrency")
    plt.xlabel("Concurrency (simultaneous requests)")
    plt.ylabel("TTFT p95 (ms)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark comparison plots.")
    parser.add_argument("--input-dir", type=Path, default=Path("results/raw_runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_summaries(args.input_dir)
    plot_throughput(runs, args.output_dir / "throughput_vs_concurrency.png")
    plot_ttft_p95(runs, args.output_dir / "ttft_p95_comparison.png")


if __name__ == "__main__":
    main()
