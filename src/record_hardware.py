#!/usr/bin/env python3
"""Capture exact GPU, CUDA, driver, and library versions into hardware.json."""

import argparse
import importlib.metadata
import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def get_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def get_nvidia_smi_info() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        name, mem_mb, driver = [x.strip() for x in first_line.split(",")]
        return {
            "name": name,
            "vram_total_mb": int(mem_mb),
            "driver_version": driver,
        }
    except Exception as exc:
        return {"error": str(exc)}


def get_cuda_version() -> str:
    try:
        import torch

        return torch.version.cuda or "cpu"
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Record hardware and package versions.")
    parser.add_argument("--output", type=Path, default=Path("configs/hardware.json"))
    args = parser.parse_args()

    gpu_info = get_nvidia_smi_info()
    gpu_info["cuda_version"] = get_cuda_version()

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "gpu": gpu_info,
        "packages": {
            "torch": get_pkg_version("torch"),
            "transformers": get_pkg_version("transformers"),
            "vllm": get_pkg_version("vllm"),
            "bitsandbytes": get_pkg_version("bitsandbytes"),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved hardware profile -> {args.output}")


if __name__ == "__main__":
    main()
