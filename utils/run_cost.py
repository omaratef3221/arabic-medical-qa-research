"""
Run-cost bookkeeping for revision R2: wall time, GPU-hours, peak GPU memory
per device, package versions. Everything here ends up in the W&B run summary
or config (W&B is the system of record; nothing is kept on disk).
"""

import importlib
import os
import sys
import time

GIB = 1024 ** 3

_PACKAGES = ["torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate",
             "datasets", "tokenizers", "sentencepiece", "huggingface_hub", "wandb", "safetensors",
             "gptqmodel", "llmcompressor"]


def package_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in _PACKAGES:
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            continue  # optional package not installed in this env
    return out


def env_name() -> str:
    return (os.environ.get("R2_ENV_NAME")
            or os.environ.get("CONDA_DEFAULT_ENV")
            or os.path.basename(sys.prefix))


def n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def reset_gpu_peaks():
    import torch
    for i in range(n_gpus()):
        try:
            torch.cuda.reset_peak_memory_stats(i)
        except RuntimeError:
            pass   # device not initialised yet in this process: nothing to reset


def gpu_peaks(prefix: str) -> dict:
    """Peak allocated / reserved memory per device and in total, in GiB."""
    import torch
    out, alloc_total, reserved_total = {}, 0.0, 0.0
    for i in range(n_gpus()):
        try:
            alloc = torch.cuda.max_memory_allocated(i) / GIB
            reserved = torch.cuda.max_memory_reserved(i) / GIB
        except RuntimeError:
            alloc = reserved = 0.0   # device never used by this process
        out[f"{prefix}_peak_mem_gib_gpu{i}"] = round(alloc, 3)
        out[f"{prefix}_peak_reserved_gib_gpu{i}"] = round(reserved, 3)
        alloc_total += alloc
        reserved_total += reserved
    out[f"{prefix}_peak_mem_gib_total"] = round(alloc_total, 3)
    out[f"{prefix}_peak_reserved_gib_total"] = round(reserved_total, 3)
    return out


class Stopwatch:
    def __init__(self):
        self.t0 = time.time()

    def seconds(self) -> float:
        return time.time() - self.t0
