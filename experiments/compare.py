"""Head-to-head continual-learning comparison CLI (`SpringV6` vs `Dense Transformer`, Level 6D `v6.3.0-locked`).

Usage:
    python -m experiments.compare \
        --spring runs/scale_10m_v6/metrics.json \
        --transformer runs/scale_10m_transformer/metrics.json \
        [--out runs/comparison_summary.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .telemetry import atomic_write_json

COMPARE_SCHEMA_VERSION: str = "6.3.0-locked"


def _fmt_float(val: float | None, digits: int = 4, *, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _extract_run_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    mat = metrics["val_bpb_matrix"]
    if len(mat) != 3 or any(len(row) != 3 for row in mat):
        raise ValueError(f"Expected 3x3 val_bpb_matrix in metrics for {metrics.get('experiment_name')!r}.")
    r = [[float(v) for v in row] for row in mat]
    phase_names = [str(n) for n in metrics.get("phase_names", ["phase1", "phase2", "phase3"])]
    phase_stats = metrics.get("phase_stats", [])
    total_train_sec = float(sum(float(ps.get("elapsed_sec", 0.0)) for ps in phase_stats))
    delta_forgetting = {
        phase_names[0]: r[2][0] - r[0][0],
        phase_names[1]: r[2][1] - r[1][1],
    }
    return {
        "experiment_name": str(metrics.get("experiment_name", "unknown")),
        "model_kind": str(metrics.get("model_kind", "unknown")),
        "device": str(metrics.get("device", "unknown")),
        "compute_dtype": str(metrics.get("compute_dtype", "unknown")),
        "total_params": int(metrics["parameter_breakdown"]["total_params"]),
        "phase_names": phase_names,
        "bpb_init": [float(v) for v in metrics["bpb_init"]],
        "val_bpb_matrix": r,
        "avg_final_val_bpb": float(metrics["avg_final_val_bpb"]),
        "bwt": float(metrics["bwt"]),
        "fwt": float(metrics["fwt"]),
        "delta_forgetting": delta_forgetting,
        "bytes_per_sec": float(metrics.get("bytes_per_sec", 0.0)),
        "total_train_sec": total_train_sec,
        "hot_plug_max_diff": metrics.get("hot_plug_max_diff"),
        "peak_vram_by_seq_len": dict(metrics.get("peak_vram_by_seq_len", {})),
    }


def compare_runs(
    spring_metrics: dict[str, Any],
    transformer_metrics: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Build a head-to-head Markdown table and structured JSON summary comparing SpringV6 vs Dense Transformer."""
    sp = _extract_run_summary(spring_metrics)
    tr = _extract_run_summary(transformer_metrics)
    p0, p1, p2 = sp["phase_names"][:3]

    deltas = {
        "avg_final_val_bpb_diff": sp["avg_final_val_bpb"] - tr["avg_final_val_bpb"],
        "bwt_diff": sp["bwt"] - tr["bwt"],
        "fwt_diff": sp["fwt"] - tr["fwt"],
        "forgetting_phase1_diff": sp["delta_forgetting"][p0] - tr["delta_forgetting"][p0],
        "forgetting_phase2_diff": sp["delta_forgetting"][p1] - tr["delta_forgetting"][p1],
        "throughput_ratio_spring_over_transformer": (
            sp["bytes_per_sec"] / tr["bytes_per_sec"] if tr["bytes_per_sec"] > 0.0 else None
        ),
    }

    seq_lens = sorted(
        set(sp["peak_vram_by_seq_len"].keys()) | set(tr["peak_vram_by_seq_len"].keys()),
        key=lambda s: int(s),
    )
    vram_table: dict[str, dict[str, float | None]] = {}
    for sl in seq_lens:
        sp_e = sp["peak_vram_by_seq_len"].get(sl, {})
        tr_e = tr["peak_vram_by_seq_len"].get(sl, {})
        vram_table[sl] = {
            "spring_peak_vram_mb": sp_e.get("peak_vram_mb"),
            "transformer_peak_vram_mb": tr_e.get("peak_vram_mb"),
            "spring_forward_ms": sp_e.get("forward_ms"),
            "transformer_forward_ms": tr_e.get("forward_ms"),
        }

    lines: list[str] = [
        "# Head-to-Head Continual Benchmark: SpringV6 vs Dense Transformer",
        "",
        "## 1. Headline Metrics (Lower BPB & Lower BWT = Better; Higher FWT = Better)",
        "",
        "| Metric | SpringV6 | Dense Transformer | Delta (`Spring - Transformer`) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Experiment | `{sp['experiment_name']}` | `{tr['experiment_name']}` | — |",
        f"| Device / Dtype | `{sp['device']} / {sp['compute_dtype']}` | `{tr['device']} / {tr['compute_dtype']}` | — |",
        f"| Total Params | `{sp['total_params']:,}` | `{tr['total_params']:,}` | `{sp['total_params'] - tr['total_params']:+,}` |",
        f"| **Avg Final Val BPB** | **{sp['avg_final_val_bpb']:.4f}** | **{tr['avg_final_val_bpb']:.4f}** | **{deltas['avg_final_val_bpb_diff']:+.4f}** |",
        f"| **BWT (Forgetting)** | **{sp['bwt']:+.4f}** | **{tr['bwt']:+.4f}** | **{deltas['bwt_diff']:+.4f}** |",
        f"| **FWT (Learning Gain)** | **{sp['fwt']:+.4f}** | **{tr['fwt']:+.4f}** | **{deltas['fwt_diff']:+.4f}** |",
        f"| Throughput (`bytes/sec`) | `{sp['bytes_per_sec']:.1f}` | `{tr['bytes_per_sec']:.1f}` | `{_fmt_float(deltas['throughput_ratio_spring_over_transformer'], 2)}x` |",
        f"| Total Train Time (`s`) | `{sp['total_train_sec']:.2f}` | `{tr['total_train_sec']:.2f}` | `{sp['total_train_sec'] - tr['total_train_sec']:+.2f}` |",
        "",
        "## 2. 3x3 Held-Out Val BPB Matrices & Post-Phase-3 Forgetting (`ΔForgetting`)",
        "",
        f"| After Phase | Spring `{p0}` | Spring `{p1}` | Spring `{p2}` | Transformer `{p0}` | Transformer `{p1}` | Transformer `{p2}` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Init (`R_0`) | {sp['bpb_init'][0]:.4f} | {sp['bpb_init'][1]:.4f} | {sp['bpb_init'][2]:.4f} | {tr['bpb_init'][0]:.4f} | {tr['bpb_init'][1]:.4f} | {tr['bpb_init'][2]:.4f} |",
    ]
    for idx, pname in enumerate((p0, p1, p2)):
        sr = sp["val_bpb_matrix"][idx]
        tr_r = tr["val_bpb_matrix"][idx]
        lines.append(
            f"| Phase {idx + 1} (`{pname}`) | {sr[0]:.4f} | {sr[1]:.4f} | {sr[2]:.4f} | {tr_r[0]:.4f} | {tr_r[1]:.4f} | {tr_r[2]:.4f} |"
        )
    lines.extend(
        [
            f"| **`ΔForgetting` (P3 - Peak)** | **{sp['delta_forgetting'][p0]:+.4f}** | **{sp['delta_forgetting'][p1]:+.4f}** | — | **{tr['delta_forgetting'][p0]:+.4f}** | **{tr['delta_forgetting'][p1]:+.4f}** | — |",
            "",
            "## 3. Sequence-Length Memory & Latency Scaling (`Peak VRAM MB` & `Forward ms`)",
            "",
            "| Seq Len `T` | Spring VRAM (`MB`) | Transformer VRAM (`MB`) | Spring Forward (`ms`) | Transformer Forward (`ms`) |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sl in seq_lens:
        row = vram_table[sl]
        lines.append(
            f"| `{sl}` | {_fmt_float(row['spring_peak_vram_mb'], 2)} | {_fmt_float(row['transformer_peak_vram_mb'], 2)} "
            f"| {_fmt_float(row['spring_forward_ms'], 2)} | {_fmt_float(row['transformer_forward_ms'], 2)} |"
        )

    markdown = "\n".join(lines) + "\n"
    summary: dict[str, Any] = {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "spring": sp,
        "transformer": tr,
        "deltas": deltas,
        "vram_scaling": vram_table,
        "markdown": markdown,
    }
    return markdown, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Level 6D Head-to-Head Comparison: SpringV6 vs Dense Transformer")
    parser.add_argument("--spring", type=str, required=True, help="Path to SpringV6 metrics.json.")
    parser.add_argument("--transformer", type=str, required=True, help="Path to Dense Transformer metrics.json.")
    parser.add_argument("--out", type=str, default=None, help="Optional path to write comparison_summary.json.")
    args = parser.parse_args(argv)

    spring_m = json.loads(Path(args.spring).read_text(encoding="utf-8"))
    trans_m = json.loads(Path(args.transformer).read_text(encoding="utf-8"))
    md, summary = compare_runs(spring_m, trans_m)
    print(md, flush=True)
    if args.out is not None:
        atomic_write_json(args.out, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
