"""Mandatory offline verification suite for Level 6D — Dense Transformer Head-to-Head Benchmark (`v6.3.0-locked`).

All 4 tests (`test_L6D_01` through `test_L6D_04`) run strictly offline on CPU in < 25s with 0 warnings.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from experiments.adapters import DenseTransformerAdapter, build_model, load_model_checkpoint
from experiments.compare import COMPARE_SCHEMA_VERSION, main as compare_main
from experiments.config import EXPERIMENT_SCHEMA_VERSION, ExperimentConfig, parse_minimal_yaml
from experiments.runner import run_experiment
from experiments.telemetry import compute_continual_metrics
from experiments.transformer_baseline import TransformerConfig
from spring_cell.v6 import BYTE_OFFSET

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_1M_V6_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v6.yaml"
SCALE_10M_V6_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_v6.yaml"
SMOKE_1M_TR_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_transformer.yaml"
SCALE_10M_TR_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_transformer.yaml"


def test_L6D_01_transformer_configs_and_param_parity() -> None:
    """Validate Transformer YAMLs (PyYAML & fallback), fairness parity vs SpringV6 YAMLs, and 1M/10M param budgets."""
    for v6_path, tr_path in ((SMOKE_1M_V6_YAML, SMOKE_1M_TR_YAML), (SCALE_10M_V6_YAML, SCALE_10M_TR_YAML)):
        v6_cfg = ExperimentConfig.from_file(v6_path)
        tr_cfg = ExperimentConfig.from_file(tr_path)
        tr_fallback = ExperimentConfig.from_dict(parse_minimal_yaml(tr_path.read_text(encoding="utf-8")))
        assert tr_cfg.to_dict() == tr_fallback.to_dict()

        # Fairness contract: identical stream, seed, batch/chunk, eval, VRAM probe, and generation settings
        assert tr_cfg.model_kind == "dense_transformer"
        assert tr_cfg.preset == v6_cfg.preset
        assert tr_cfg.seed == v6_cfg.seed
        assert tr_cfg.batch_size == v6_cfg.batch_size
        assert tr_cfg.chunk_bytes == v6_cfg.chunk_bytes
        assert tr_cfg.eval_batch_size == v6_cfg.eval_batch_size
        assert tr_cfg.vram_probe_seq_lens == v6_cfg.vram_probe_seq_lens
        assert tr_cfg.generation_bytes == v6_cfg.generation_bytes
        assert tr_cfg.generation_temperature == v6_cfg.generation_temperature
        assert tr_cfg.phases == v6_cfg.phases
        assert tr_cfg.hot_plug_before_phase3 == 0
        assert tr_cfg.relax_steps == 0
        assert tr_cfg.model_overrides["lr"] == pytest.approx(3e-4)
        assert tr_cfg.model_overrides["weight_decay"] == pytest.approx(0.01)
        assert tr_cfg.model_overrides["grad_clip"] == pytest.approx(1.0)

    # 1M and 10M parameter parity against SpringV6 (`1.18M` & `10.09M`, target `[9.8M, 10.8M]`)
    cfg_1m = ExperimentConfig.from_dict({**ExperimentConfig.from_file(SMOKE_1M_TR_YAML).to_dict(), "device": "cpu"})
    m_1m = build_model(cfg_1m)
    assert isinstance(m_1m, DenseTransformerAdapter)
    p_1m = int(m_1m.parameter_breakdown()["total_params"])
    assert 1_100_000 <= p_1m <= 1_300_000

    cfg_10m = ExperimentConfig.from_dict({**ExperimentConfig.from_file(SCALE_10M_TR_YAML).to_dict(), "device": "cpu"})
    m_10m = build_model(cfg_10m)
    assert isinstance(m_10m, DenseTransformerAdapter)
    p_10m = int(m_10m.parameter_breakdown()["total_params"])
    assert 9_800_000 <= p_10m <= 10_800_000

    # Config bounds reject invalid dimensions / booleans
    with pytest.raises(ValueError):
        TransformerConfig.preset_mini(d_model=65, n_heads=4)
    with pytest.raises(ValueError):
        TransformerConfig.preset_mini(d_model=12, n_heads=4)  # odd head_dim=3 invalid for RoPE
    with pytest.raises(TypeError):
        TransformerConfig.preset_mini(n_layers=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TransformerConfig.preset_mini(lr=0.0)


def test_L6D_02_transformer_causal_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify strict causality (`< 1e-6` past drift on future byte edit) and exact `0.0` `.pt` round-trip (weights+AdamW+RNG)."""
    base = ExperimentConfig.from_file(SMOKE_1M_TR_YAML)
    cfg = ExperimentConfig.from_dict(
        {
            **base.to_dict(),
            "preset": "preset_mini",
            "device": "cpu",
            "compute_dtype": "float32",
            "model_overrides": {"lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0},
        }
    )
    adapter = build_model(cfg)
    assert isinstance(adapter, DenseTransformerAdapter)
    assert adapter.checkpoint_ext == ".pt"

    gen = torch.Generator(device="cpu")
    gen.manual_seed(20266302)
    batch = torch.randint(BYTE_OFFSET + 32, BYTE_OFFSET + 123, (2, 24), generator=gen, dtype=torch.long)
    # Run 2 training steps so AdamW momentum state (`exp_avg`, `exp_avg_sq`, `step`) is active and non-zero
    ab1, cp1 = adapter.train_chunk(batch)
    ab2, cp2 = adapter.train_chunk(batch)
    assert int(ab1.item()) == 2 * 23 and int(cp1.item()) == 2 * 23
    assert int(ab2.item()) == 2 * 23 and int(cp2.item()) == 2 * 23

    # 1. Strict causality: mutating future bytes [12:] must leave logits/probs at [:12] unchanged (< 1e-6)
    x_a = batch[:, :20].clone()
    x_b = x_a.clone()
    x_b[:, 12:] = ((x_b[:, 12:] - BYTE_OFFSET + 17) % 90) + BYTE_OFFSET
    probs_a = adapter.forward_probs(x_a)
    probs_b = adapter.forward_probs(x_b)
    past_diff = float((probs_a[:, :12] - probs_b[:, :12]).abs().max().item())
    future_diff = float((probs_a[:, 12:] - probs_b[:, 12:]).abs().max().item())
    assert past_diff < 1e-6, f"Causality leak detected: past_diff={past_diff:.3e}"
    assert future_diff > 1e-4, f"Future mutation had no effect: future_diff={future_diff:.3e}"

    # 2. Atomic `.pt` checkpoint round-trip: 0.0 forward parity, 0.0 post-step AdamW parity, identical sampling
    ckpt_path = tmp_path / "transformer_rt.pt"
    adapter.save_checkpoint(ckpt_path)
    assert ckpt_path.exists()
    restored = load_model_checkpoint(cfg, ckpt_path)
    assert isinstance(restored, DenseTransformerAdapter)
    probs_rt = restored.forward_probs(x_a)
    assert float((probs_rt - probs_a).abs().max().item()) == 0.0

    # Sampled generation parity (isolated RNG restored cleanly)
    gen_orig = adapter.generate_text("def add", max_new_bytes=12, temperature=0.8)
    gen_rt = restored.generate_text("def add", max_new_bytes=12, temperature=0.8)
    assert gen_orig == gen_rt and len(gen_orig) > 0

    # Next AdamW step must remain bitwise identical after restore
    next_batch = torch.randint(BYTE_OFFSET + 32, BYTE_OFFSET + 123, (2, 24), generator=gen, dtype=torch.long)
    adapter.train_chunk(next_batch)
    restored.train_chunk(next_batch)
    p_orig_post = adapter.forward_probs(x_a)
    p_rt_post = restored.forward_probs(x_a)
    assert float((p_rt_post - p_orig_post).abs().max().item()) == 0.0


def test_L6D_03_offline_end_to_end_and_resume(tmp_path: Path) -> None:
    """Run 3-phase `--offline-smoke` with `DenseTransformerAdapter` + atomic `--resume` after Phase 1."""
    base = ExperimentConfig.from_file(SCALE_10M_TR_YAML)
    cfg = ExperimentConfig.from_dict({**base.to_dict(), "profile_steps": 1})

    # 1. Uninterrupted reference run
    ref_dir = tmp_path / "tr_ref"
    ref_metrics = run_experiment(cfg, offline_smoke=True, output_dir_override=ref_dir, device_override="cpu")
    assert (ref_dir / "metrics.json").exists()
    assert (ref_dir / "profiler_summary.txt").exists()
    for p_num in (1, 2, 3):
        assert (ref_dir / f"phase{p_num}_final.pt").exists()
    assert not (ref_dir / "phase2_hotplugged.pt").exists()

    assert ref_metrics["schema_version"] == EXPERIMENT_SCHEMA_VERSION
    assert ref_metrics["model_kind"] == "dense_transformer"
    assert ref_metrics["hot_plug_before_phase3"] == 0
    assert float(ref_metrics["hot_plug_max_diff"]) == 0.0
    assert len(ref_metrics["bpb_init"]) == 3
    assert len(ref_metrics["val_bpb_matrix"]) == 3
    assert all(len(row) == 3 for row in ref_metrics["val_bpb_matrix"])
    recomp = compute_continual_metrics(ref_metrics["bpb_init"], ref_metrics["val_bpb_matrix"])
    assert abs(float(ref_metrics["avg_final_val_bpb"]) - recomp["avg_final_val_bpb"]) < 1e-12
    assert abs(float(ref_metrics["bwt"]) - recomp["bwt"]) < 1e-12
    assert abs(float(ref_metrics["fwt"]) - recomp["fwt"]) < 1e-12
    assert set(ref_metrics["generated_samples"].keys()) == {"prose", "math", "code"}
    assert set(ref_metrics["peak_vram_by_seq_len"].keys()) == {"8", "16"}

    # 2. Interrupted run after Phase 1 -> atomic `--resume` -> exact parity
    cfg_no_prof = ExperimentConfig.from_dict({**base.to_dict(), "profile_steps": 0})
    ref2_dir = tmp_path / "tr_ref_noprof"
    ref2_metrics = run_experiment(cfg_no_prof, offline_smoke=True, output_dir_override=ref2_dir, device_override="cpu")

    res_dir = tmp_path / "tr_resumed"
    part = run_experiment(
        cfg_no_prof,
        offline_smoke=True,
        output_dir_override=res_dir,
        device_override="cpu",
        stop_after_phase=1,
    )
    assert part["status"] == "interrupted" and part["completed_phases"] == 1
    assert (res_dir / "phase1_final.pt").exists()
    assert not (res_dir / "phase2_final.pt").exists()
    assert not (res_dir / "metrics.json").exists()

    resumed_metrics = run_experiment(
        cfg_no_prof,
        resume=True,
        offline_smoke=True,
        output_dir_override=res_dir,
        device_override="cpu",
    )
    assert (res_dir / "phase2_final.pt").exists()
    assert (res_dir / "phase3_final.pt").exists()
    assert resumed_metrics["bpb_init"] == ref2_metrics["bpb_init"]
    for row_a, row_b in zip(resumed_metrics["val_bpb_matrix"], ref2_metrics["val_bpb_matrix"], strict=True):
        for va, vb in zip(row_a, row_b, strict=True):
            assert abs(float(va) - float(vb)) < 1e-12
    assert abs(float(resumed_metrics["avg_final_val_bpb"]) - float(ref2_metrics["avg_final_val_bpb"])) < 1e-12
    assert abs(float(resumed_metrics["bwt"]) - float(ref2_metrics["bwt"])) < 1e-12
    assert abs(float(resumed_metrics["fwt"]) - float(ref2_metrics["fwt"])) < 1e-12
    assert resumed_metrics["generated_samples"] == ref2_metrics["generated_samples"]


def test_L6D_04_compare_cli_generates_valid_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Run `experiments/compare.py` CLI on offline-smoke SpringV6 + Dense Transformer outputs and validate Markdown+JSON."""
    v6_cfg = ExperimentConfig.from_dict({**ExperimentConfig.from_file(SCALE_10M_V6_YAML).to_dict(), "profile_steps": 0})
    tr_cfg = ExperimentConfig.from_dict({**ExperimentConfig.from_file(SCALE_10M_TR_YAML).to_dict(), "profile_steps": 0})
    v6_dir = tmp_path / "cmp_v6"
    tr_dir = tmp_path / "cmp_tr"
    run_experiment(v6_cfg, offline_smoke=True, output_dir_override=v6_dir, device_override="cpu")
    run_experiment(tr_cfg, offline_smoke=True, output_dir_override=tr_dir, device_override="cpu")
    capsys.readouterr()  # clear runner progress logs before testing compare CLI stdout

    out_json = tmp_path / "comparison_summary.json"
    rc = compare_main(
        [
            "--spring",
            str(v6_dir / "metrics.json"),
            "--transformer",
            str(tr_dir / "metrics.json"),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()

    stdout = capsys.readouterr().out
    for expected in (
        "SpringV6 vs Dense Transformer",
        "Avg Final Val BPB",
        "BWT (Forgetting)",
        "FWT (Learning Gain)",
        "ΔForgetting",
        "Peak VRAM MB",
    ):
        assert expected in stdout

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["schema_version"] == COMPARE_SCHEMA_VERSION
    assert summary["spring"]["model_kind"] == "spring_v6"
    assert summary["transformer"]["model_kind"] == "dense_transformer"
    assert set(summary["deltas"].keys()) == {
        "avg_final_val_bpb_diff",
        "bwt_diff",
        "fwt_diff",
        "forgetting_phase1_diff",
        "forgetting_phase2_diff",
        "throughput_ratio_spring_over_transformer",
    }
    assert set(summary["vram_scaling"].keys()) == {"8", "16"}
    assert summary["markdown"].strip() == stdout.strip()

    # Verify Colab notebook has valid nbformat 4 JSON and wires Level 6D Cells 6 & 7 cleanly
    nb = json.loads((REPO_ROOT / "notebooks" / "colab_level6b.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "experiments/configs/scale_10m_transformer.yaml" in all_src
    assert "{DRIVE_RUNS}/scale_10m_transformer" in all_src
    assert "experiments.compare" in all_src
    assert "{DRIVE_RUNS}/scale_10m_v6/metrics.json" in all_src
    assert "{DRIVE_RUNS}/scale_10m_transformer/metrics.json" in all_src
