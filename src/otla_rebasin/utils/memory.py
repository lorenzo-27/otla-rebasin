"""Best-effort process-local reclamation; never changes system swap policy."""

from __future__ import annotations

import ctypes
import gc
from pathlib import Path

import torch


def reclaim_process_memory() -> dict[str, float]:
    """Release unreachable objects and unused allocator pages at task boundaries.

    Live tensors are unaffected. malloc_trim is optional (Linux/glibc), and
    cannot release live or fragmented allocations. Values are in GiB.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)
    except (AttributeError, OSError):
        pass
    metrics = {}
    for path, fields in (
        ("/proc/self/status", {"VmRSS": "rss_gib", "VmHWM": "peak_rss_gib", "VmSwap": "swap_gib"}),
        ("/proc/meminfo", {"MemAvailable": "system_available_gib"}),
    ):
        try:
            for line in Path(path).read_text().splitlines():
                key, _, value = line.partition(":")
                if key in fields:
                    metrics[fields[key]] = float(value.split()[0]) / (1024 * 1024)
        except (OSError, ValueError, IndexError):
            pass
    return metrics
