"""Unified Level 6B continual-learning benchmark runner & CLI (`v6.1.0-locked`).

Usage:
    python -m experiments.runner --config experiments/configs/scale_10m_v6.yaml [--resume] [--offline-smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .adapters import (
    BenchmarkModel,
    build_model,
    load_model_checkpoint,
    resolve_compute_dtype,
    resolve_device,
    run_cuda_smoke_check,
    run_triton_parity_and_speed_gate,
)
from .config import EXPERIMENT_SCHEMA_VERSION, ExperimentConfig
from .datasets import HFByteStream, OfflineSyntheticStream, PhaseDataset, pack_tokens_to_batches
from .telemetry import (
    atomic_write_json,
    compute_continual_metrics,
    measure_peak_vram_by_seq_len,
    run_torch_profiler,
)


def _config_sha256(cfg: ExperimentConfig) -> str:
    d = cfg.to_dict()
    d.pop("output_dir", None)
    d.pop("device", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()


def _apply_offline_smoke_overrides(cfg: ExperimentConfig) -> ExperimentConfig:
    """Scale down a full 1M/10M YAML config for fast (<10s) deterministic zero-internet CPU smoke verification."""
    mini_phases = tuple(
        replace(p, train_bytes=min(p.train_bytes, 64), val_bytes=min(p.val_bytes, 64))
        for p in cfg.phases
    )
    overrides = dict(cfg.model_overrides)
    if cfg.model_kind == "dense_transformer":
        overrides.update(
            {
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 2,
                "d_ff": 64,
                "max_seq_len": 64,
            }
        )
        hot_plug = 0
        relax_s = 0
    else:
        overrides.update(
            {
                "d_byte": 16,
                "d_vocab_head": 16,
                "depth": 1,
                "d_model": 16,
                "n_heads": 2,
                "d_head": 8,
                "d_ff": 16,
                "n_routed_experts": 4,
                "init_active_experts": 2,
                "top_k_experts": 2,
                "sketch_dim": 16,
            }
        )
        hot_plug = cfg.hot_plug_before_phase3
        relax_s = 1
    return replace(
        cfg,
        preset="preset_mini",
        model_overrides=overrides,
        device="cpu",
        compute_dtype="float32",
        batch_size=2,
        chunk_bytes=8,
        eval_batch_size=2,
        hot_plug_before_phase3=hot_plug,
        relax_steps=relax_s,
        checkpoint_every_steps=0,
        profile_warmup_steps=min(cfg.profile_warmup_steps, 1),
        profile_steps=min(cfg.profile_steps, 1),
        vram_probe_seq_lens=(8, 16),
        generation_bytes=6,
        phases=mini_phases,
    )


def _save_val_cache(path: Path, datasets: list[PhaseDataset]) -> Path:
    arrays: dict[str, np.ndarray] = {
        f"val_{idx}": np.asarray(ds.val_tokens, dtype=np.int64) for idx, ds in enumerate(datasets)
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _load_val_cache(path: Path, n_phases: int, eval_batch_size: int, chunk_bytes: int) -> list[list[torch.Tensor]]:
    out: list[list[torch.Tensor]] = []
    with np.load(path, allow_pickle=False) as data:
        for idx in range(n_phases):
            out.append(pack_tokens_to_batches(data[f"val_{idx}"].tolist(), eval_batch_size, chunk_bytes, drop_last=False))
    return out


def _evaluate_all_domains(model: BenchmarkModel, val_batches_per_phase: list[list[torch.Tensor]]) -> tuple[list[float], list[float]]:
    bpbs: list[float] = []
    crs: list[float] = []
    for batches in val_batches_per_phase:
        ev = model.evaluate_bpb(batches)
        bpbs.append(ev["bpb"])
        crs.append(ev["compression_ratio"])
    return bpbs, crs


def run_experiment(
    cfg: ExperimentConfig,
    *,
    resume: bool = False,
    offline_smoke: bool = False,
    output_dir_override: str | Path | None = None,
    device_override: str | None = None,
    stop_after_phase: int | None = None,
) -> dict[str, Any]:
    """Execute the unified 3-phase Zero-Replay continual benchmark with atomic checkpoints and `--resume`."""
    eff_cfg = _apply_offline_smoke_overrides(cfg) if offline_smoke else cfg
    if output_dir_override is not None:
        eff_cfg = replace(eff_cfg, output_dir=str(output_dir_override))
    if device_override is not None:
        eff_cfg = replace(eff_cfg, device=device_override)

    out_dir = Path(eff_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    val_cache_path = out_dir / "val_cache.npz"
    metrics_path = out_dir / "metrics.json"
    profiler_path = out_dir / "profiler_summary.txt"

    resolved_dev = resolve_device(eff_cfg.device)
    resolved_dt = resolve_compute_dtype(eff_cfg.compute_dtype, resolved_dev)
    cfg_hash = _config_sha256(eff_cfg)

    # 1. Mandatory pre-training CUDA Smoke & Triton Parity/Speed Gates for SpringV6 on GPU
    if eff_cfg.model_kind == "spring_v6":
        cuda_smoke = run_cuda_smoke_check(device=resolved_dev, compute_dtype=resolved_dt)
        triton_gate = run_triton_parity_and_speed_gate(device=resolved_dev, compute_dtype=resolved_dt)
    else:
        cuda_smoke = {"ran": False, "passed": True, "reason": f"not_applicable_{eff_cfg.model_kind}"}
        triton_gate = {"ran": False, "parity_passed": True, "reason": f"not_applicable_{eff_cfg.model_kind}"}
    smoke_status = (
        "passed"
        if cuda_smoke.get("ran") and cuda_smoke.get("passed")
        else ("failed" if cuda_smoke.get("ran") else str(cuda_smoke.get("reason", "skipped")))
    )
    if triton_gate.get("ran"):
        triton_status = (
            f"passed ({triton_gate['speedup_x']:.2f}x | "
            f"pt={triton_gate['pytorch_ms_per_step']:.1f}ms -> tri={triton_gate['triton_ms_per_step']:.1f}ms | "
            f"{triton_gate['triton_bytes_per_sec']:.0f} B/s)"
        )
    else:
        triton_status = str(triton_gate.get("reason", "skipped"))
    print(
        f"[{eff_cfg.name}] device={resolved_dev} dtype={resolved_dt} "
        f"cuda_smoke={smoke_status} triton_gate={triton_status}",
        flush=True,
    )

    # 2. Load or initialize resume state & model (handles pre-checkpoint crash cleanly!)
    resuming = resume and state_path.exists()
    state: dict[str, Any]
    if resuming:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("schema_version") != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError(f"State schema mismatch: {state.get('schema_version')!r} != {EXPERIMENT_SCHEMA_VERSION!r}.")
        if state.get("config_sha256") != cfg_hash:
            raise ValueError("Cannot --resume: config hash differs from saved state.json.")
        ckpt_name = state.get("last_checkpoint")
        if ckpt_name is None:
            if int(state.get("completed_phases", 0)) == 0 and int(state.get("in_phase_step", 0)) == 0:
                model = build_model(eff_cfg)
            else:
                raise FileNotFoundError("Cannot --resume: state indicates progress but last_checkpoint is None.")
        else:
            ckpt_path = Path(ckpt_name)
            if not ckpt_path.is_absolute():
                ckpt_path = out_dir / ckpt_path
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Cannot --resume: checkpoint {ckpt_path} not found.")
            model = load_model_checkpoint(eff_cfg, ckpt_path)
        state.setdefault("triton_gate", triton_gate)
    else:
        model = build_model(eff_cfg)
        state = {
            "schema_version": EXPERIMENT_SCHEMA_VERSION,
            "config_sha256": cfg_hash,
            "completed_phases": 0,
            "in_phase_index": 0,
            "in_phase_step": 0,
            "in_phase_bytes": 0.0,
            "in_phase_patches": 0.0,
            "in_phase_elapsed": 0.0,
            "bpb_init": None,
            "val_bpb_matrix": [],
            "val_compression_matrix": [],
            "phase_stats": [],
            "capacity_by_phase": [],
            "hot_plug_done": False,
            "hot_plug_max_diff": 0.0 if eff_cfg.hot_plug_before_phase3 == 0 else None,
            "profiler": {"ran": False, "top_ops": []},
            "cuda_smoke": cuda_smoke,
            "triton_gate": triton_gate,
            "last_checkpoint": None,
        }

    # 3. Build strictly isolated Train / Held-out Val byte streams (reuse val_cache.npz ONLY when actively resuming)
    stream = OfflineSyntheticStream(model.tokenizer) if offline_smoke else HFByteStream(model.tokenizer)
    completed_init = int(state["completed_phases"])
    phase_datasets: list[PhaseDataset | None] = []
    if resuming and val_cache_path.exists():
        val_batches_all = _load_val_cache(val_cache_path, len(eff_cfg.phases), eff_cfg.eval_batch_size, eff_cfg.chunk_bytes)
        for p_idx, p in enumerate(eff_cfg.phases):
            if (p_idx + 1) <= completed_init:
                phase_datasets.append(None)
            else:
                phase_datasets.append(
                    stream.build_phase(p, eff_cfg.batch_size, eff_cfg.chunk_bytes, eff_cfg.eval_batch_size, eff_cfg.seed)
                )
    else:
        built = [
            stream.build_phase(p, eff_cfg.batch_size, eff_cfg.chunk_bytes, eff_cfg.eval_batch_size, eff_cfg.seed)
            for p in eff_cfg.phases
        ]
        _save_val_cache(val_cache_path, built)
        val_batches_all = [ds.val_batches for ds in built]
        phase_datasets = list(built)

    # 4. Initial zero-shot Held-out Val BPB (`R_0`) before Phase 1
    if state["bpb_init"] is None:
        bpb_init, _ = _evaluate_all_domains(model, val_batches_all)
        state["bpb_init"] = bpb_init
        atomic_write_json(state_path, state)

    # 5. Sequential 3-Phase Zero-Replay Continual Training Loop
    for p_idx, (phase, ds) in enumerate(zip(eff_cfg.phases, phase_datasets, strict=True)):
        phase_num = p_idx + 1
        if phase_num <= int(state["completed_phases"]):
            continue
        assert ds is not None

        # Live Hot-Plug (+2 experts) before Phase 3 with bitwise 0.0 check + atomic post-Hot-Plug checkpoint
        if phase_num == 3 and eff_cfg.hot_plug_before_phase3 > 0 and not state["hot_plug_done"]:
            probe_prose = val_batches_all[0][0][:1]
            probe_math = val_batches_all[1][0][:1]
            p_prose_pre = model.forward_probs(probe_prose)
            p_math_pre = model.forward_probs(probe_math)

            added = model.hot_plug_experts(eff_cfg.hot_plug_before_phase3)
            if added is not None:
                p_prose_post = model.forward_probs(probe_prose)
                p_math_post = model.forward_probs(probe_math)
                diff_p = float((p_prose_post - p_prose_pre).abs().max().detach().cpu().item())
                diff_m = float((p_math_post - p_math_pre).abs().max().detach().cpu().item())
                hp_diff = max(diff_p, diff_m)
                if hp_diff != 0.0:
                    raise RuntimeError(
                        f"Hot-Plug +{eff_cfg.hot_plug_before_phase3} violated bitwise 0.0 invariance: max_diff={hp_diff:.3e}"
                    )
                state["hot_plug_max_diff"] = hp_diff
                print(
                    f"[Hot-Plug] +{eff_cfg.hot_plug_before_phase3} experts before Phase 3 | max_diff={hp_diff:.3e}",
                    flush=True,
                )
                ckpt_hp = model.save_checkpoint(out_dir / f"phase2_hotplugged{model.checkpoint_ext}")
                state["last_checkpoint"] = ckpt_hp.name
            state["hot_plug_done"] = True
            atomic_write_json(state_path, state)

        batches = ds.train_batches
        same_phase_resume = int(state["in_phase_index"]) == p_idx and int(state["in_phase_step"]) > 0
        start_step = int(state["in_phase_step"]) if same_phase_resume else 0
        bytes_seen = float(state.get("in_phase_bytes", 0.0)) if same_phase_resume else 0.0
        patches_seen = float(state.get("in_phase_patches", 0.0)) if same_phase_resume else 0.0
        elapsed_total = float(state.get("in_phase_elapsed", 0.0)) if same_phase_resume else 0.0
        state["in_phase_index"] = p_idx
        model.reset_state(batch_size=int(batches[0].shape[0]))
        print(
            f"[Phase {phase_num}/3: {phase.name}] starting {len(batches)} steps "
            f"(resume_step={start_step}, wraps={ds.train_wraps})",
            flush=True,
        )

        # Inline torch.profiler on Phase 1 start (zero wasted steps, zero per-step D2H sync)
        if phase_num == 1 and start_step == 0 and eff_cfg.profile_steps > 0:
            prof_res = run_torch_profiler(
                model,
                batches,
                warmup_steps=eff_cfg.profile_warmup_steps,
                active_steps=eff_cfg.profile_steps,
                summary_path=profiler_path,
            )
            state["profiler"] = prof_res
            start_step = int(prof_res.get("steps_consumed", 0))
            bytes_seen += float(prof_res.get("bytes_total", 0.0))
            patches_seen += float(prof_res.get("patches_total", 0.0))
            elapsed_total += float(prof_res.get("elapsed_sec", 0.0))

        bytes_acc = torch.zeros((), device=model.device, dtype=torch.int64)
        patches_acc = torch.zeros((), device=model.device, dtype=torch.int64)
        t_loop0 = time.perf_counter()
        for step_idx in range(start_step, len(batches)):
            ab, cp = model.train_chunk(batches[step_idx])
            bytes_acc = bytes_acc + ab
            patches_acc = patches_acc + cp

            if (step_idx + 1) % 50 == 0 or (step_idx + 1) == len(batches):
                dt_now = elapsed_total + (time.perf_counter() - t_loop0)
                print(
                    f"[Phase {phase_num}/3: {phase.name}] step {step_idx + 1}/{len(batches)} ({dt_now:.1f}s)",
                    flush=True,
                )

            if eff_cfg.checkpoint_every_steps > 0 and ((step_idx + 1) % eff_cfg.checkpoint_every_steps == 0):
                if model.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(model.device)
                now = time.perf_counter()
                bytes_seen += float(bytes_acc.detach().cpu().item())
                patches_seen += float(patches_acc.detach().cpu().item())
                elapsed_total += now - t_loop0
                bytes_acc.zero_()
                patches_acc.zero_()
                t_loop0 = now

                ckpt_mid = model.save_checkpoint(out_dir / f"phase{phase_num}_latest{model.checkpoint_ext}")
                state["in_phase_step"] = step_idx + 1
                state["in_phase_bytes"] = bytes_seen
                state["in_phase_patches"] = patches_seen
                state["in_phase_elapsed"] = elapsed_total
                state["last_checkpoint"] = ckpt_mid.name
                atomic_write_json(state_path, state)

        if model.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(model.device)
        elapsed_total += time.perf_counter() - t_loop0
        bytes_seen += float(bytes_acc.detach().cpu().item())
        patches_seen += float(patches_acc.detach().cpu().item())

        if eff_cfg.relax_steps > 0:
            model.relax(steps=eff_cfg.relax_steps)

        # Save phase-end atomic checkpoint before read-only validation
        ckpt_final = model.save_checkpoint(out_dir / f"phase{phase_num}_final{model.checkpoint_ext}")
        val_bpbs, val_crs = _evaluate_all_domains(model, val_batches_all)

        state["val_bpb_matrix"].append(val_bpbs)
        state["val_compression_matrix"].append(val_crs)
        cap_p = model.capacity_report()
        state["capacity_by_phase"].append(cap_p)
        print(
            f"[Phase {phase_num}/3: {phase.name}] done | val_bpb={[round(v, 3) for v in val_bpbs]} "
            f"| {bytes_seen / max(1e-9, elapsed_total):.0f} B/s | k_bb={cap_p.get('mean_k_backbone', 0.0):.3f}",
            flush=True,
        )
        state["phase_stats"].append(
            {
                "phase": phase_num,
                "name": phase.name,
                "steps": len(batches),
                "train_bytes_processed": bytes_seen,
                "patches_closed": patches_seen,
                "train_wraps": ds.train_wraps,
                "elapsed_sec": elapsed_total,
                "bytes_per_sec": bytes_seen / max(1e-9, elapsed_total),
                "patches_per_sec": patches_seen / max(1e-9, elapsed_total),
                "val_bpbs": val_bpbs,
                "val_compression_ratios": val_crs,
            }
        )
        state["completed_phases"] = phase_num
        state["in_phase_index"] = phase_num
        state["in_phase_step"] = 0
        state["in_phase_bytes"] = 0.0
        state["in_phase_patches"] = 0.0
        state["in_phase_elapsed"] = 0.0
        state["last_checkpoint"] = ckpt_final.name
        atomic_write_json(state_path, state)

        if stop_after_phase is not None and phase_num >= stop_after_phase:
            return {"status": "interrupted", "completed_phases": phase_num, "state_path": str(state_path)}

    # 6. Final continual metrics (`3x3` BPB, `BWT`, `FWT`), VRAM scaling probe & 3 open-ended generation samples
    continual = compute_continual_metrics(state["bpb_init"], state["val_bpb_matrix"])
    peak_vram = measure_peak_vram_by_seq_len(model, eff_cfg.vram_probe_seq_lens, batch_size=1)
    generated_samples: dict[str, str] = {}
    generated_samples_greedy: dict[str, str] = {}
    if eff_cfg.generation_bytes > 0:
        for phase in eff_cfg.phases:
            sample = model.generate_text(
                phase.prompt, max_new_bytes=eff_cfg.generation_bytes, temperature=eff_cfg.generation_temperature
            )
            generated_samples[phase.name] = sample
            generated_samples_greedy[phase.name] = (
                sample
                if eff_cfg.generation_temperature <= 0.0
                else model.generate_text(phase.prompt, max_new_bytes=eff_cfg.generation_bytes, temperature=0.0)
            )

    total_bytes = sum(float(ps["train_bytes_processed"]) for ps in state["phase_stats"])
    total_patches = sum(float(ps["patches_closed"]) for ps in state["phase_stats"])
    total_elapsed = sum(float(ps["elapsed_sec"]) for ps in state["phase_stats"])

    metrics: dict[str, Any] = {
        "schema_version": EXPERIMENT_SCHEMA_VERSION,
        "experiment_name": eff_cfg.name,
        "model_kind": eff_cfg.model_kind,
        "preset": eff_cfg.preset,
        "device": resolved_dev,
        "compute_dtype": resolved_dt,
        "offline_smoke": offline_smoke,
        "parameter_breakdown": model.parameter_breakdown(),
        "cuda_smoke": state["cuda_smoke"],
        "triton_gate": state.get("triton_gate", triton_gate),
        "phase_names": [p.name for p in eff_cfg.phases],
        "bpb_init": state["bpb_init"],
        "val_bpb_matrix": state["val_bpb_matrix"],
        "avg_final_val_bpb": continual["avg_final_val_bpb"],
        "bwt": continual["bwt"],
        "fwt": continual["fwt"],
        "hot_plug_before_phase3": eff_cfg.hot_plug_before_phase3,
        "hot_plug_max_diff": state["hot_plug_max_diff"],
        "bytes_per_sec": total_bytes / max(1e-9, total_elapsed),
        "patches_per_sec": total_patches / max(1e-9, total_elapsed),
        "compression_ratios": state["val_compression_matrix"][-1],
        "peak_vram_by_seq_len": peak_vram,
        "phase_stats": state["phase_stats"],
        "capacity_by_phase": state["capacity_by_phase"],
        "profiler": state["profiler"],
        "generation_temperature": eff_cfg.generation_temperature,
        "generated_samples": generated_samples,
        "generated_samples_greedy": generated_samples_greedy,
    }
    atomic_write_json(metrics_path, metrics)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Level 6B Unified Continual-Learning Experiment Runner (v6.1.0-locked)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML or JSON experiment config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory (e.g. Google Drive path).")
    parser.add_argument("--resume", action="store_true", help="Resume from saved state.json and latest checkpoint.")
    parser.add_argument("--offline-smoke", action="store_true", help="Run fast deterministic offline synthetic smoke test.")
    parser.add_argument("--device", type=str, default=None, choices=("auto", "cpu", "cuda"), help="Override target device.")
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.from_file(args.config)
    metrics = run_experiment(
        cfg,
        resume=args.resume,
        offline_smoke=args.offline_smoke,
        output_dir_override=args.output_dir,
        device_override=args.device,
    )
    print(
        f"[{metrics.get('experiment_name', 'run')}] "
        f"avg_final_val_bpb={metrics['avg_final_val_bpb']:.4f} "
        f"bwt={metrics['bwt']:+.4f} fwt={metrics['fwt']:+.4f} "
        f"hot_plug_diff={metrics['hot_plug_max_diff']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
