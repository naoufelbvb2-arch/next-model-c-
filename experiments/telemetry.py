"""Continual metrics (`3x3` Val BPB, `BWT`, `FWT`), VRAM scaling probe, `torch.profiler`, and atomic JSON I/O (`v6.1.0-locked`)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from spring_cell.v6 import BOS_ID

from .adapters import BenchmarkModel


def atomic_write_text(filepath: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text via sibling temp file + `os.replace()`."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def atomic_write_json(filepath: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write formatted JSON via temp file + `os.replace()`."""
    return atomic_write_text(filepath, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def compute_continual_metrics(
    bpb_init: Sequence[float],
    val_bpb_matrix: Sequence[Sequence[float]],
) -> dict[str, float]:
    """Compute Level 6B Section 5 metrics from `R_0` and the `3x3` Held-out Val BPB matrix `R[i][j]`."""
    if len(bpb_init) != 3 or len(val_bpb_matrix) != 3 or any(len(row) != 3 for row in val_bpb_matrix):
        raise ValueError("Expected 3 initial BPBs and a 3x3 val_bpb_matrix.")
    r0 = [float(x) for x in bpb_init]
    r = [[float(v) for v in row] for row in val_bpb_matrix]
    avg_final = (r[2][0] + r[2][1] + r[2][2]) / 3.0
    bwt = 0.5 * ((r[2][0] - r[0][0]) + (r[2][1] - r[1][1]))
    fwt = ((r0[0] - r[0][0]) + (r0[1] - r[1][1]) + (r0[2] - r[2][2])) / 3.0
    return {
        "avg_final_val_bpb": avg_final,
        "bwt": bwt,
        "fwt": fwt,
    }


def measure_peak_vram_by_seq_len(
    model: BenchmarkModel,
    seq_lens: Sequence[int],
    batch_size: int = 1,
) -> dict[str, dict[str, float | None]]:
    """Measure read-only forward latency and peak CUDA VRAM (MB) across sequence lengths `T`."""
    use_cuda = model.device.type == "cuda" and torch.cuda.is_available()
    results: dict[str, dict[str, float | None]] = {}
    for seq_len in seq_lens:
        t_len = int(seq_len)
        dummy = torch.full((batch_size, t_len), BOS_ID, device=model.device, dtype=torch.long)
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(model.device)
            torch.cuda.synchronize(model.device)
        t0 = time.perf_counter()
        _ = model.forward_probs(dummy)
        if use_cuda:
            torch.cuda.synchronize(model.device)
            peak_mb: float | None = float(torch.cuda.max_memory_allocated(model.device)) / (1024.0 * 1024.0)
        else:
            peak_mb = None
        results[str(t_len)] = {
            "peak_vram_mb": peak_mb,
            "forward_ms": (time.perf_counter() - t0) * 1000.0,
        }
    return results


def run_torch_profiler(
    model: BenchmarkModel,
    batches: Sequence[torch.Tensor],
    *,
    warmup_steps: int,
    active_steps: int,
    summary_path: str | Path,
    top_n: int = 15,
) -> dict[str, Any]:
    """Profile `warmup_steps + active_steps` zero-sync training steps and write top-15 hotspots to `profiler_summary.txt`."""
    if active_steps <= 0 or not batches:
        return {"ran": False, "top_ops": []}

    use_cuda = model.device.type == "cuda" and torch.cuda.is_available()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    sort_by = "cuda_time_total" if use_cuda else "cpu_time_total"

    total_steps = min(len(batches), warmup_steps + active_steps)
    actual_warmup = min(warmup_steps, max(0, total_steps - 1))
    actual_active = total_steps - actual_warmup
    bytes_t = torch.zeros((), device=model.device, dtype=torch.int64)
    patches_t = torch.zeros((), device=model.device, dtype=torch.int64)
    t0 = time.perf_counter()

    for s in range(actual_warmup):
        ab, cp = model.train_chunk(batches[s])
        bytes_t = bytes_t + ab
        patches_t = patches_t + cp
    if use_cuda:
        torch.cuda.synchronize(model.device)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=use_cuda,
        profile_memory=use_cuda,
        acc_events=True,
    ) as prof:
        for s in range(actual_warmup, total_steps):
            ab, cp = model.train_chunk(batches[s])
            bytes_t = bytes_t + ab
            patches_t = patches_t + cp
        if use_cuda:
            torch.cuda.synchronize(model.device)
    elapsed_sec = time.perf_counter() - t0

    avgs = prof.key_averages()
    atomic_write_text(summary_path, avgs.table(sort_by=sort_by, row_limit=top_n) + "\n")

    def _op_cuda_us(evt: Any) -> float:
        return float(getattr(evt, "device_time_total", getattr(evt, "cuda_time_total", 0.0)))

    def _op_cpu_us(evt: Any) -> float:
        return float(getattr(evt, "cpu_time_total", 0.0))

    sorted_ops = sorted(
        avgs,
        key=lambda e: _op_cuda_us(e) if use_cuda else _op_cpu_us(e),
        reverse=True,
    )[:top_n]
    top_ops = [
        {
            "name": str(e.key),
            "count": int(e.count),
            "cpu_time_total_ms": _op_cpu_us(e) / 1000.0,
            "cuda_time_total_ms": _op_cuda_us(e) / 1000.0,
            "self_cpu_memory_mb": float(getattr(e, "self_cpu_memory_usage", 0)) / (1024.0 * 1024.0),
            "self_device_memory_mb": float(
                getattr(e, "self_device_memory_usage", getattr(e, "self_cuda_memory_usage", 0))
            )
            / (1024.0 * 1024.0),
        }
        for e in sorted_ops
    ]
    return {
        "ran": True,
        "sort_by": sort_by,
        "warmup_steps": actual_warmup,
        "active_steps": actual_active,
        "steps_consumed": total_steps,
        "bytes_total": float(bytes_t.detach().cpu().item()),
        "patches_total": float(patches_t.detach().cpu().item()),
        "elapsed_sec": elapsed_sec,
        "summary_path": str(Path(summary_path)),
        "top_ops": top_ops,
    }
