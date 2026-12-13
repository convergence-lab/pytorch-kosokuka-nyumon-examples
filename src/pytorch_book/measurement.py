"""Synchronized wall time, device time, peak memory and result export."""

import csv
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def percentile(samples, fraction):
    return statistics.quantiles(samples, n=100, method="inclusive")[round(fraction * 100) - 1] if len(samples) > 1 else samples[0]


def measure(fn, device, warmup=3, repeats=10, *, setup=None):
    """Setup runs before timing each sample, e.g. to build a backward graph."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats >= 1")
    cuda = device.type == "cuda"
    if cuda:
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    walls, events, allocated, reserved = [], [], [], []
    for i in range(1 + warmup + repeats):
        args = () if setup is None else setup()
        synchronize(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        if cuda:
            start.record()
        fn(*args)
        if cuda:
            stop.record()
        synchronize(device)
        elapsed = (time.perf_counter() - begin) * 1000
        del args
        if i == 0:
            first = elapsed
        elif i > warmup:
            walls.append(elapsed)
            if cuda:
                events.append(start.elapsed_time(stop))
                allocated.append(torch.cuda.max_memory_allocated(device) / 2**20)
                reserved.append(torch.cuda.max_memory_reserved(device) / 2**20)
    return {
        "first_ms": first, "median_ms": statistics.median(walls),
        "p95_ms": percentile(walls, .95), "samples_ms": walls,
        "cuda_ms": statistics.median(events) if cuda else None,
        "allocated_mib": max(allocated) if cuda else None,
        "reserved_mib": max(reserved) if cuda else None,
    }


def write_results(path, device, rows, settings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "os": platform.platform(),
           "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": str(device),
           "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(gpu=props.name, capability=[props.major, props.minor],
                   total_mib=props.total_memory / 2**20)
        try:
            env["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            env["driver"] = None
    document = {"environment": env, "settings": settings, "rows": rows}
    path.with_suffix(".json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with path.with_suffix(".csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
