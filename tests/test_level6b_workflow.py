"""Mandatory offline local verification suite for Level 6B (`v6.1.0-locked`).

Tests `test_L6B_01` through `test_L6B_06` run strictly offline on CPU in < 30s with 0 warnings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch

from experiments.adapters import SpringV6Adapter, build_model, resolve_compute_dtype, run_cuda_smoke_check
from experiments.config import EXPERIMENT_SCHEMA_VERSION, ExperimentConfig, PhaseSpec, parse_minimal_yaml
from experiments.datasets import OfflineSyntheticStream
from experiments.runner import main as runner_main, run_experiment
from experiments.telemetry import compute_continual_metrics
from spring_cell.v6 import EOS_ID

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_1M_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v6.yaml"
SCALE_10M_YAML = REPO_ROOT / "experiments" / "configs" / "scale_10m_v6.yaml"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_level6b.ipynb"


def test_L6B_01_yaml_configs_valid_and_10m_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate `smoke_1m_v6.yaml` & `scale_10m_v6.yaml` (both PyYAML & built-in minimal YAML fallback) and 10M budget."""
    for cfg_path in (SMOKE_1M_YAML, SCALE_10M_YAML):
        cfg_default = ExperimentConfig.from_file(cfg_path)
        cfg_fallback = ExperimentConfig.from_dict(parse_minimal_yaml(cfg_path.read_text(encoding="utf-8")))
        assert cfg_default.to_dict() == cfg_fallback.to_dict()
        assert len(cfg_default.phases) == 3
        assert [p.name for p in cfg_default.phases] == ["prose", "math", "code"]
        assert cfg_default.hot_plug_before_phase3 == 2
        assert cfg_default.model_overrides.get("auto_wake") is True
        assert cfg_default.model_overrides.get("protect_backbone") is True

    cfg_1m = ExperimentConfig.from_file(SMOKE_1M_YAML)
    assert cfg_1m.preset == "preset_1m"
    assert all(p.train_bytes == 2 * 1024 * 1024 and p.val_bytes == 256 * 1024 for p in cfg_1m.phases)

    cfg_10m = ExperimentConfig.from_file(SCALE_10M_YAML)
    assert cfg_10m.preset == "preset_10m"
    assert cfg_10m.batch_size == 32 and cfg_10m.chunk_bytes == 256
    assert cfg_10m.vram_probe_seq_lens == (128, 512, 2048)
    assert all(p.train_bytes == 15 * 1024 * 1024 and p.val_bytes == 512 * 1024 for p in cfg_10m.phases)

    # Verify auto-precision policy: CPU -> float32; T4 (emulated bf16 only) -> float32; A100/L4 (native bf16) -> bfloat16
    assert resolve_compute_dtype("auto", "cpu") == "float32"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert resolve_compute_dtype("auto", "cuda") == "float32"  # T4: emulated only -> float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert resolve_compute_dtype("auto", "cuda") == "bfloat16"  # A100/L4: native bf16 -> bfloat16
    monkeypatch.undo()
    model_10m = build_model(ExperimentConfig.from_dict({**cfg_10m.to_dict(), "device": "cpu"}))
    assert isinstance(model_10m, SpringV6Adapter)
    bd = model_10m.parameter_breakdown()
    assert 9_500_000 <= int(bd["total_params"]) <= 10_600_000
    assert float(bd["vocab_head_share"]) < 0.002

    # Verify invalid config bounds are strictly rejected
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({**cfg_1m.to_dict(), "phases": cfg_1m.to_dict()["phases"][:2]})
    with pytest.raises(TypeError):
        ExperimentConfig.from_dict({**cfg_1m.to_dict(), "batch_size": True})
    for bad_temp, exc_t in ((-0.1, ValueError), (float("nan"), ValueError), (True, TypeError)):
        with pytest.raises(exc_t):
            ExperimentConfig.from_dict({**cfg_1m.to_dict(), "generation_temperature": bad_temp})


def test_L6B_02_dataset_strict_train_val_isolation() -> None:
    """Verify zero Train/Held-out Val contamination, zero domain tags, `<EOS>` separators, and `(B, chunk_bytes)` packing."""
    cfg = ExperimentConfig.from_file(SMOKE_1M_YAML)
    stream = OfflineSyntheticStream()

    for p in cfg.phases:
        mini_p = PhaseSpec(
            name=p.name,
            dataset_id=p.dataset_id,
            train_bytes=2048,
            val_bytes=512,
            prompt=p.prompt,
            dataset_config=p.dataset_config,
            train_split=p.train_split,
            val_split=p.val_split,
            format_kind=p.format_kind,
        )
        ds = stream.build_phase(mini_p, batch_size=4, chunk_bytes=64, eval_batch_size=2, seed=20266102)
        assert len(ds.val_doc_hashes) >= 1 and len(ds.train_doc_hashes) >= 1
        assert ds.val_doc_hashes.isdisjoint(ds.train_doc_hashes), f"Contamination in {p.name}"
        assert len(ds.train_tokens) == 2048
        assert len(ds.val_tokens) == 512
        assert EOS_ID in ds.train_tokens and EOS_ID in ds.val_tokens

        # Confirm zero domain tags in decoded streams
        dec_train = stream.tokenizer.decode(ds.train_tokens)
        dec_val = stream.tokenizer.decode(ds.val_tokens)
        for tag in ("<TEXT>", "<MATH>", "<CODE>"):
            assert tag not in dec_train and tag not in dec_val

        # Confirm rectangular (B, chunk_bytes) batches
        assert len(ds.train_batches) >= 1 and len(ds.val_batches) >= 1
        for batch in ds.train_batches:
            assert batch.shape == (4, 64) and batch.dtype == torch.long
        for batch in ds.val_batches:
            assert batch.shape == (2, 64) and batch.dtype == torch.long


def test_L6B_03_offline_end_to_end_3phase_hotplug_and_metrics(tmp_path: Path) -> None:
    """Full offline-smoke CLI run: 3 phases, Hot-Plug +2 with 0.0 diff, 3x3 Val BPB/BWT/FWT, profiler, and 3 generations."""
    out_dir = tmp_path / "e2e_run"
    rc = runner_main(
        [
            "--config",
            str(SCALE_10M_YAML),
            "--output-dir",
            str(out_dir),
            "--offline-smoke",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    metrics_file = out_dir / "metrics.json"
    prof_file = out_dir / "profiler_summary.txt"
    assert metrics_file.exists() and prof_file.exists()
    for p_num in (1, 2, 3):
        assert (out_dir / f"phase{p_num}_final.npz").exists()

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics["schema_version"] == EXPERIMENT_SCHEMA_VERSION
    assert metrics["offline_smoke"] is True
    assert metrics["phase_names"] == ["prose", "math", "code"]
    assert metrics["hot_plug_before_phase3"] == 2
    assert float(metrics["hot_plug_max_diff"]) == 0.0

    # Verify Hot-Plug grew experts from 4 -> 6 between Phase 2 and Phase 3
    cap_p2 = metrics["capacity_by_phase"][1]["layers"][0]["total"]
    cap_p3 = metrics["capacity_by_phase"][2]["layers"][0]["total"]
    assert cap_p3 == cap_p2 + 2

    # Verify exact 3x3 Val BPB matrix & BWT/FWT formulas
    mat = metrics["val_bpb_matrix"]
    bpb_init = metrics["bpb_init"]
    assert len(bpb_init) == 3 and len(mat) == 3 and all(len(row) == 3 for row in mat)
    recomputed = compute_continual_metrics(bpb_init, mat)
    assert abs(float(metrics["avg_final_val_bpb"]) - recomputed["avg_final_val_bpb"]) < 1e-12
    assert abs(float(metrics["bwt"]) - recomputed["bwt"]) < 1e-12
    assert abs(float(metrics["fwt"]) - recomputed["fwt"]) < 1e-12

    # Verify profiler top-ops, VRAM probe table, and 3 generated samples
    assert metrics["profiler"]["ran"] is True
    assert 1 <= len(metrics["profiler"]["top_ops"]) <= 15
    assert len(prof_file.read_text(encoding="utf-8").strip()) > 0
    assert set(metrics["peak_vram_by_seq_len"].keys()) == {"8", "16"}
    assert set(metrics["generated_samples"].keys()) == {"prose", "math", "code"}
    assert all(isinstance(v, str) and len(v) > 0 for v in metrics["generated_samples"].values())
    assert run_cuda_smoke_check(device="cpu")["ran"] is False


def test_L6B_04_atomic_resume_after_interruption(tmp_path: Path) -> None:
    """Interrupt cleanly after Phase 1, then `--resume` and verify exact completion & parity with uninterrupted run."""
    base_cfg = ExperimentConfig.from_file(SMOKE_1M_YAML)
    cfg = ExperimentConfig.from_dict({**base_cfg.to_dict(), "profile_steps": 0})

    # 1. Clean uninterrupted reference run
    ref_dir = tmp_path / "ref"
    ref_metrics = run_experiment(cfg, offline_smoke=True, output_dir_override=ref_dir, device_override="cpu")

    # 2. Interrupted run: stop after Phase 1, then resume
    res_dir = tmp_path / "resumed"
    part = run_experiment(
        cfg,
        offline_smoke=True,
        output_dir_override=res_dir,
        device_override="cpu",
        stop_after_phase=1,
    )
    assert part["status"] == "interrupted" and part["completed_phases"] == 1
    assert (res_dir / "phase1_final.npz").exists()
    assert not (res_dir / "phase2_final.npz").exists()
    assert not (res_dir / "metrics.json").exists()

    resumed_metrics = run_experiment(
        cfg,
        resume=True,
        offline_smoke=True,
        output_dir_override=res_dir,
        device_override="cpu",
    )
    assert (res_dir / "phase2_final.npz").exists()
    assert (res_dir / "phase3_final.npz").exists()
    assert (res_dir / "metrics.json").exists()
    assert float(resumed_metrics["hot_plug_max_diff"]) == 0.0

    # Exact parity on 3x3 Val BPB matrix, BWT, FWT, and generated completions!
    assert resumed_metrics["bpb_init"] == ref_metrics["bpb_init"]
    for row_a, row_b in zip(resumed_metrics["val_bpb_matrix"], ref_metrics["val_bpb_matrix"], strict=True):
        for va, vb in zip(row_a, row_b, strict=True):
            assert abs(float(va) - float(vb)) < 1e-12
    assert abs(float(resumed_metrics["avg_final_val_bpb"]) - float(ref_metrics["avg_final_val_bpb"])) < 1e-12
    assert abs(float(resumed_metrics["bwt"]) - float(ref_metrics["bwt"])) < 1e-12
    assert abs(float(resumed_metrics["fwt"]) - float(ref_metrics["fwt"])) < 1e-12
    assert resumed_metrics["generated_samples"] == ref_metrics["generated_samples"]


def test_L6B_05_colab_notebook_valid_json() -> None:
    """Verify `notebooks/colab_level6b.ipynb` & `README.md` wire real GitHub + Drive persistence cleanly."""
    assert COLAB_NOTEBOOK.exists()
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5

    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "nvidia-smi" in all_src
    assert "drive.mount" in all_src
    assert "/content/drive/MyDrive/SpringCell_Colab" in all_src
    assert "/content/spring_cell" in all_src
    assert "naoufelbvb2-arch/next-model-c-" in all_src
    assert "GITHUB_TOKEN" in all_src
    assert "datasets" in all_src and "pyyaml" in all_src
    assert "experiments/configs/smoke_1m_v6.yaml" in all_src
    assert "experiments/configs/scale_10m_v6.yaml" in all_src
    assert "{DRIVE_RUNS}/smoke_1m_v6" in all_src and "{DRIVE_RUNS}/scale_10m_v6" in all_src
    assert 'Path(DRIVE_RUNS) / "scale_10m_v6"' in all_src
    assert "--resume" in all_src
    assert "metrics.json" in all_src and "profiler_summary.txt" in all_src

    # Reject placeholder GitHub URLs, credentials in URLs, and hardcoded local OS paths
    for forbidden in ("YOUR_ORG", "<your-org>", "<owner>", "<repo>", "@github.com", "C:/Users", "/Users/"):
        assert forbidden not in all_src
    assert re.search(r"[A-Za-z]:\\", all_src) is None

    # Confirm README.md Colab badge matches the exact GitHub repo & Drive workspace
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "https://colab.research.google.com/github/naoufelbvb2-arch/next-model-c-/blob/main/notebooks/colab_level6b.ipynb"
        in readme_text
    )
    assert "/content/drive/MyDrive/SpringCell_Colab" in readme_text


def test_L6B_06_stiffness_kinetics_stride_overlap_and_flushed_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify non-petrifying 512/1920-step stiffness kinetics, stride-(T-1) byte continuity, progress logs, & temp=0.8."""
    import math
    from experiments.datasets import pack_tokens_to_batches
    from spring_cell.v6 import SpringV6Config

    # 1. Both YAML configs must stay strictly below petrification (k_shared < 0.60) over full Phase-1 step budgets
    for yaml_path in (SMOKE_1M_YAML, SCALE_10M_YAML):
        ec = ExperimentConfig.from_file(yaml_path)
        assert ec.generation_temperature == 0.8
        vc = getattr(SpringV6Config, ec.preset)(**ec.model_overrides)
        assert vc.error_ema_init == 1.0
        steps_p1 = ec.phases[0].train_bytes // (ec.batch_size * (ec.chunk_bytes - 1))
        g_err = math.exp(-0.525 / (2.0 * vc.sigma_e * vc.sigma_e))
        k_sh = 0.0
        for _ in range(steps_p1):
            k_sh += (vc.alpha_k * vc.shared_alpha_k_mult) * (1.0 - k_sh) * g_err
        assert k_sh < 0.60, f"{yaml_path.name} petrifies shared backbone: k_shared={k_sh:.3f} over {steps_p1} steps"

    # 2. Stride-(chunk_bytes - 1) overlap preserves boundary byte 255 across consecutive chunks (0 dropped bytes)
    tokens = list(range(4, 4 + 520))
    batches = pack_tokens_to_batches(tokens, batch_size=1, chunk_bytes=256, drop_last=True)
    assert len(batches) == 2
    assert int(batches[0][0, -1].item()) == int(batches[1][0, 0].item()) == 4 + 255

    # 3. Colab cells 3 & 4 must BOTH run unbuffered python (-u / PYTHONUNBUFFERED=1)
    nb_cells = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    runner_cells = ["".join(c.get("source", [])) for c in nb_cells if "experiments.runner" in "".join(c.get("source", []))]
    assert len(runner_cells) == 2
    for cell_src in runner_cells:
        assert "PYTHONUNBUFFERED=1" in cell_src and "python -u -m experiments.runner" in cell_src

    # 4. runner.py emits flushed phase progress logs (no cuda_smoke=None) and records sampled (0.8) + greedy completions
    cfg = ExperimentConfig.from_dict({**ExperimentConfig.from_file(SMOKE_1M_YAML).to_dict(), "profile_steps": 0})
    metrics = run_experiment(cfg, offline_smoke=True, output_dir_override=tmp_path / "prog", device_override="cpu")
    stdout = capsys.readouterr().out
    assert "cuda_smoke=None" not in stdout and "cuda_smoke=cuda_unavailable" in stdout
    assert "[Phase 1/3" in stdout and "[Phase 3/3" in stdout and "[Hot-Plug]" in stdout
    assert float(metrics["generation_temperature"]) == 0.8
    assert set(metrics["generated_samples_greedy"].keys()) == {"prose", "math", "code"}
