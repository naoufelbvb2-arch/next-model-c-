"""Mandatory verification suite for Level 6C — Profiler-Guided Triton Kernels (`v6.2.0-locked`).

Tests `test_L6C_01` through `test_L6C_03` run locally on Windows CPU (< 15s, 0 warnings);
`test_L6C_04` automatically activates on CUDA + Triton runtimes (e.g. Colab L4/A100).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import experiments.adapters as adapters_mod
from experiments.adapters import run_triton_parity_and_speed_gate
from experiments.config import ExperimentConfig
from experiments.runner import run_experiment
from spring_cell.v6 import (
    BOS_ID,
    BYTE_OFFSET,
    PAD_ID,
    VALID_USE_TRITON,
    FrozenByteNgramSketch,
    SpringV6Config,
    SpringV6Network,
    is_triton_available,
    should_use_triton,
    triton_gated_delta_bwd,
    triton_gated_delta_fwd,
    triton_gated_ema_bwd,
    triton_gated_ema_fwd,
    triton_implicit_euler_spring_update,
    triton_sliding_context_ema,
    triton_surprise_patcher_fwd,
    validate_triton_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRITON_MODULE = REPO_ROOT / "src" / "spring_cell" / "v6" / "triton_kernels.py"
SMOKE_1M_YAML = REPO_ROOT / "experiments" / "configs" / "smoke_1m_v6.yaml"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_level6b.ipynb"


def _scalar_reference_ngram_sketch(
    sketch: FrozenByteNgramSketch,
    byte_ids: torch.Tensor,
    pad_mask: torch.Tensor,
    prev_byte_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference scalar-loop implementation of `FrozenByteNgramSketch.compute_sequence`."""
    b_size, seq_len = byte_ids.shape
    out = torch.zeros((b_size, seq_len, sketch.sketch_dim), device=byte_ids.device, dtype=sketch.compute_dtype)
    prev = prev_byte_id.clone()
    for t in range(seq_len):
        bt = byte_ids[:, t]
        is_pad = pad_mask[:, t]
        uni = sketch._uni.index_select(0, bt)
        bi_idx = ((prev * 131 + bt) & 511).to(torch.long)
        bi = sketch._bi.index_select(0, bi_idx)
        vec = 0.65 * uni + 0.35 * bi
        out[:, t, :] = torch.where(is_pad.unsqueeze(-1), 0.0, vec)
        prev = torch.where(is_pad, prev, bt)
    return out, prev


def test_L6C_01_config_and_auto_fallback_on_cpu(tmp_path: Path) -> None:
    """Validate `use_triton` bounds, bitwise CPU auto/off fallback, explicit RuntimeError for `'on'`, & sketch parity."""
    assert VALID_USE_TRITON == ("auto", "on", "off")
    default_cfg = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32")
    assert default_cfg.use_triton == "auto"

    for bad_val in ("yes", "", "cuda", "AUTO", True, False, 1, None):
        with pytest.raises((ValueError, TypeError)):
            SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", use_triton=bad_val)  # type: ignore[arg-type]

    # Explicit `use_triton="on"` must fail loudly with RuntimeError on CPU (or without Triton)
    cfg_on = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", use_triton="on")
    with pytest.raises(RuntimeError):
        SpringV6Network(cfg_on, seed=20266201)
    with pytest.raises(RuntimeError):
        validate_triton_mode("on", torch.device("cpu"))
    with pytest.raises(RuntimeError):
        validate_triton_mode("on", torch.device("cuda"), compute_dtype=torch.float64)
    cpu_t = torch.zeros((2, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        should_use_triton("on", cpu_t)
    with pytest.raises(RuntimeError):
        should_use_triton("on", torch.zeros((2, 4), dtype=torch.float64))
    assert should_use_triton("off", cpu_t) is False
    assert should_use_triton("auto", cpu_t) is False
    assert should_use_triton("auto", torch.zeros((2, 4), dtype=torch.float64)) is False

    # Every Triton kernel wrapper must raise RuntimeError explicitly on CPU tensors
    z4 = torch.zeros((1, 2, 1, 4), dtype=torch.float32)
    z3 = torch.zeros((1, 2, 1, 1), dtype=torch.float32)
    zm = torch.ones((1, 2), dtype=torch.bool)
    zs = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        triton_gated_delta_fwd(z4, z4, z4, z3, z3, zm, zs, 4)
    with pytest.raises(RuntimeError):
        triton_gated_delta_bwd(z4, z4, z4, z4, z3, z3, zs.unsqueeze(0), zm, 4)
    z_ema = torch.zeros((1, 2, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        triton_gated_ema_fwd(z_ema, z_ema, zm, torch.zeros((1, 4)))
    with pytest.raises(RuntimeError):
        triton_gated_ema_bwd(z_ema, z_ema, z_ema, z_ema, zm)
    with pytest.raises(RuntimeError):
        triton_sliding_context_ema(z_ema, torch.zeros((1, 4)), zm, 0.2)
    with pytest.raises(RuntimeError):
        triton_surprise_patcher_fwd(
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.long),
            torch.zeros((1, 2), dtype=torch.bool),
            torch.zeros((1, 2), dtype=torch.bool),
            z_ema,
            z_ema,
            torch.tensor(1.0, dtype=torch.float64),
            torch.zeros((1, 4)),
            torch.zeros((1, 4)),
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1,), dtype=torch.float64),
            torch.zeros((1,), dtype=torch.bool),
            patch_l_min=2,
            patch_l_max=6,
            entropy_delta=0.4,
            newline_id=BYTE_OFFSET + ord("\n"),
        )
    w_cpu = torch.zeros((4, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        triton_implicit_euler_spring_update(
            w_cpu, w_cpu, w_cpu, w_cpu, w_cpu, torch.zeros((4,)), 0.01, torch.tensor(0.5), default_cfg
        )

    # Bitwise identical execution between `use_triton="auto"` and `use_triton="off"` on CPU
    cfg_auto = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", use_triton="auto")
    cfg_off = SpringV6Config.preset_mini(device="cpu", compute_dtype="float32", use_triton="off")
    net_auto = SpringV6Network(cfg_auto, seed=20266211)
    net_off = SpringV6Network(cfg_off, seed=20266211)
    sample = torch.tensor(
        [
            net_auto.tokenizer.encode("def add(x, y):\n    return x + y\n"),
            net_auto.tokenizer.encode("The quick brown fox jumps over!\n"),
        ],
        dtype=torch.long,
    )
    r_auto = net_auto.train_chunk(sample)
    r_off = net_off.train_chunk(sample)
    assert float((r_auto.ce_loss - r_off.ce_loss).abs().item()) == 0.0
    assert float((net_auto.decoder.W_out.W - net_off.decoder.W_out.W).abs().max().item()) == 0.0
    assert float((net_auto.blocks[0].gd.W_q.W - net_off.blocks[0].gd.W_q.W).abs().max().item()) == 0.0
    assert float((net_auto.blocks[0].moe.shared_expert.W1.W - net_off.blocks[0].moe.shared_expert.W1.W).abs().max().item()) == 0.0

    # Checkpoint load_checkpoint auto-downgrades saved `use_triton="on"` -> `"auto"` when loading on CPU
    ckpt = tmp_path / "forced_on.npz"
    net_auto.save_checkpoint(ckpt)
    with np.load(ckpt, allow_pickle=False) as raw:
        arrays = {k: raw[k] for k in raw.files}
    meta = json.loads(arrays["metadata_utf8"].tobytes().decode("utf-8"))
    meta["config"]["use_triton"] = "on"
    arrays["metadata_utf8"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    np.savez(ckpt, **arrays)
    loaded_cpu = SpringV6Network.load_checkpoint(ckpt, device="cpu")
    assert loaded_cpu.config.use_triton == "auto"
    with pytest.raises(RuntimeError):
        SpringV6Network.load_checkpoint(ckpt, device="cpu", use_triton="on")

    # Vectorized FrozenByteNgramSketch must match scalar-loop reference bitwise across leading/interior/trailing PADs
    sketch = FrozenByteNgramSketch(260, 16, seed=20266212, device=torch.device("cpu"), compute_dtype=torch.float32)
    b_ids = torch.tensor(
        [
            [PAD_ID, PAD_ID, BYTE_OFFSET + 65, BYTE_OFFSET + 66, PAD_ID, BYTE_OFFSET + 67, PAD_ID],
            [BYTE_OFFSET + 97, PAD_ID, PAD_ID, BYTE_OFFSET + 98, BYTE_OFFSET + 99, PAD_ID, PAD_ID],
            [PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID],
        ],
        dtype=torch.long,
    )
    pm = b_ids == PAD_ID
    prev0 = torch.tensor([BOS_ID, BYTE_OFFSET + 42, BYTE_OFFSET + 77], dtype=torch.long)
    vec_out, vec_prev = sketch.compute_sequence(b_ids, pm, prev0)
    ref_out, ref_prev = _scalar_reference_ngram_sketch(sketch, b_ids, pm, prev0)
    assert float((vec_out - ref_out).abs().max().item()) == 0.0
    assert torch.equal(vec_prev, ref_prev)


def test_L6C_02_dual_ast_guard_on_triton_module() -> None:
    """Verify `triton_kernels.py` passes Zero-Autograd, Zero-Sync (entire file), & guarded Triton import AST rules."""
    assert TRITON_MODULE.exists()
    source = TRITON_MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(TRITON_MODULE))

    forbidden_autograd = {"backward", "autograd", "Parameter", "Module", "requires_grad_"}
    forbidden_sync = {"item", "cpu", "numpy", "tolist", "nonzero"}

    # Check every import of `triton` is inside a `try ... except ImportError` block
    guarded_triton_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            catches_import_error = any(
                (h.type is None)
                or (isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError"))
                or (
                    isinstance(h.type, ast.Tuple)
                    and any(isinstance(e, ast.Name) and e.id in ("ImportError", "ModuleNotFoundError") for e in h.type.elts)
                )
                for h in node.handlers
            )
            if catches_import_error:
                for stmt in node.body:
                    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                        guarded_triton_lines.add(stmt.lineno)

    found_triton_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "torch.nn" in alias.name or "torch.autograd" in alias.name:
                    raise AssertionError(f"Forbidden autograd/nn import {alias.name}")
                if alias.name == "triton" or alias.name.startswith("triton."):
                    found_triton_import = True
                    assert node.lineno in guarded_triton_lines, f"Unguarded triton import at line {node.lineno}"
        if isinstance(node, ast.ImportFrom) and node.module:
            if "torch.nn" in node.module or "torch.autograd" in node.module:
                raise AssertionError(f"Forbidden autograd/nn import {node.module}")
            if node.module == "triton" or node.module.startswith("triton."):
                found_triton_import = True
                assert node.lineno in guarded_triton_lines, f"Unguarded triton import at line {node.lineno}"
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_autograd, f"Forbidden Autograd `.{node.attr}` at line {node.lineno}"
            assert node.attr not in forbidden_sync, f"Forbidden host sync `.{node.attr}` at line {node.lineno}"
            if node.attr == "nn" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.nn at line {node.lineno}")
            if node.attr == "manual_seed" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.manual_seed at line {node.lineno}")
        if isinstance(node, ast.keyword) and node.arg == "requires_grad":
            assert isinstance(node.value, ast.Constant) and node.value.value is False

    assert found_triton_import, "Expected guarded `import triton` inside triton_kernels.py."
    assert isinstance(is_triton_available(), bool)


def test_L6C_03_triton_gate_schema_and_cpu_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify clean CPU / missing-Triton skip schema, runner integration, and Colab Cell 5 `"triton_gate"` output."""
    cpu_gate = run_triton_parity_and_speed_gate(device="cpu", compute_dtype="float32")
    assert cpu_gate == {"ran": False, "parity_passed": True, "reason": "cuda_unavailable"}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(adapters_mod, "is_triton_available", lambda: False)
    no_tri_gate = run_triton_parity_and_speed_gate(device="cuda", compute_dtype="auto")
    assert no_tri_gate == {"ran": False, "parity_passed": True, "reason": "triton_unavailable"}
    monkeypatch.undo()

    # Exercise `_check_triton_parity_for_dtype` orchestration directly on CPU (float32 & bfloat16, `off` vs `auto`)
    cpu_parity = adapters_mod._check_triton_parity_for_dtype("cpu", "float32", _triton_mode="auto")
    assert cpu_parity["max_diff"] == 0.0 and cpu_parity["patch_idx_diff"] == 0
    assert cpu_parity["min_cosine"] == pytest.approx(1.0)
    bf16_cpu_parity = adapters_mod._check_triton_parity_for_dtype("cpu", "bfloat16", _triton_mode="auto")
    assert bf16_cpu_parity["max_diff"] == 0.0 and bf16_cpu_parity["patch_idx_diff"] == 0

    # Offline runner must record `"triton_gate"` in metrics.json and emit flushed status line
    cfg = ExperimentConfig.from_dict({**ExperimentConfig.from_file(SMOKE_1M_YAML).to_dict(), "profile_steps": 0})
    out_dir = tmp_path / "l6c_runner"
    metrics = run_experiment(cfg, offline_smoke=True, output_dir_override=out_dir, device_override="cpu")
    stdout = capsys.readouterr().out
    assert "triton_gate=cuda_unavailable" in stdout
    assert metrics["triton_gate"] == {"ran": False, "parity_passed": True, "reason": "cuda_unavailable"}
    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["triton_gate"] == metrics["triton_gate"]

    # Colab notebook Cell 5 must remain valid JSON and display `"triton_gate"`
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cell5 = next(c for c in nb["cells"] if c.get("id") == "cell-5-report")
    cell5_src = "".join(cell5.get("source", []))
    assert '"triton_gate"' in cell5_src


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_available()),
    reason="Requires CUDA GPU and Triton (automatically enabled on Colab L4/A100).",
)
def test_L6C_04_cuda_triton_exact_parity() -> None:
    """Live CUDA + Triton parity (`float32 < 1e-5`, exact `patch_idx == 0`, `bf16 cos > 0.9999`) & speedup check."""
    res = run_triton_parity_and_speed_gate(device="cuda", compute_dtype="auto")
    assert res["ran"] is True
    assert res["parity_passed"] is True
    assert float(res["fp32_max_diff"]) < 1e-5
    assert int(res["fp32_patch_idx_diff"]) == 0
    if res["bf16_checked"]:
        assert float(res["bf16_min_cosine"]) > 0.9999
        assert float(res["bf16_max_diff"]) < 2e-2
    assert float(res["pytorch_ms_per_step"]) > 0.0
    assert float(res["triton_ms_per_step"]) > 0.0
    assert float(res["speedup_x"]) > 0.0
    assert float(res["triton_bytes_per_sec"]) > 0.0
