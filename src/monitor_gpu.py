#!/usr/bin/env python3
"""Background GPU telemetry logger (VRAM, utilization, power) every 500ms."""

import argparse
import csv
import signal
import sys
import time
from pathlib import Path

try:
    import pynvml
except ImportError:
    pynvml = None


RUNNING = True


def handle_signal(signum, frame) -> None:
    global RUNNING
    RUNNING = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Log GPU VRAM, utilization, and power draw.")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path.")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index.")
    parser.add_argument("--interval-ms", type=int, default=500, help="Sampling interval in ms.")
    args = parser.parse_args()

    if pynvml is None:
        print("Error: nvidia-ml-py (pynvml) is not installed.", file=sys.stderr)
        sys.exit(1)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu_index)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    peak_vram_mb = 0.0
    utils = []
    powers = []

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "vram_used_mb", "gpu_util_pct", "power_w"])

        while RUNNING:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except pynvml.NVMLError:
                power_w = 0.0

            vram_mb = mem.used / (1024 * 1024)
            peak_vram_mb = max(peak_vram_mb, vram_mb)
            utils.append(util.gpu)
            powers.append(power_w)

            writer.writerow([round(time.time(), 3), round(vram_mb, 1), util.gpu, round(power_w, 2)])
            f.flush()
            time.sleep(args.interval_ms / 1000.0)

    pynvml.nvmlShutdown()
    avg_util = sum(utils) / len(utils) if utils else 0.0
    avg_power = sum(powers) / len(powers) if powers else 0.0
    print(
        f"GPU monitor stopped. Peak VRAM: {peak_vram_mb:.1f} MB | "
        f"Avg Util: {avg_util:.1f}% | Avg Power: {avg_power:.1f} W"
    )


if __name__ == "__main__":
    main()
