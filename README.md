# Predictive Spring Architecture (`spring_cell`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naoufelbvb2-arch/next-model-c-/blob/main/notebooks/colab_level6b.ipynb)

Zero-backpropagation continual learning built around 3-state elastic springs `(w, w0, k)`, local Predictive Coding (PC) inference, serialized dormant pools, Thresholded Top-K routing, and coupled selective temporal gates.

## Architecture Tiers

| Tier | Versions | Backend | Status | Tests | Scope |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Levels 1–5B** | `1.1.0-locked` – `5.2.1-locked` | NumPy (`float64`) | Frozen reference archive | 246 | Reference progression from single spring cell to deep selective residual columns (Level 3 discarded). |
| **Level 5C** | `5.3.2-locked` | PyTorch (zero-autograd) | Frozen baseline (git tag) | 30 | Batched CPU/CUDA-interface real-text engine with Byte-Level UTF-8, orthogonal projection, and `.npz` checkpoints. |
| **Level 6** | `v6.x` (planned) | PyTorch / GPU | Not yet implemented | — | Isolated scaling tier for 10M-parameter BPE/CUDA training and Dense Transformer benchmarking. |

> **Import note:** `spring_cell` top-level (`src/spring_cell/__init__.py`) re-exports Levels 1–2 only. Import Levels 4A–5C directly from their submodules (e.g., `from spring_cell.torch_realtext_network import TorchRealTextNetwork`).

## Install & Verify

Requires Python `>=3.12`.

```bash
# NumPy reference core (Levels 1-5B) + pytest
pip install -e ".[dev]"
pytest --ignore-glob="tests/test_level5c_*.py" -q   # 246 NumPy tests (Level 5C tests require torch)

# Full environment including Level 5C PyTorch engine
pip install -e ".[dev,torch]"

# Fast Level 5C health check (29 tests: contracts + invariants)
OMP_NUM_THREADS=1 pytest tests/test_level5c_contracts.py tests/test_level5c_invariants.py -q

# Full suite (276 tests; includes multi-minute continual ablations)
OMP_NUM_THREADS=1 pytest -v
```

On Windows PowerShell 5.1, prefix commands with `$env:OMP_NUM_THREADS="1";` instead of `OMP_NUM_THREADS=1`.

## Colab Pro (A100) & Google Drive Workspace

- Launch [`notebooks/colab_level6b.ipynb`](notebooks/colab_level6b.ipynb) via the **Open in Colab** badge above (or reopen `/content/drive/MyDrive/SpringCell_Colab/notebooks/colab_level6b.ipynb` directly from Google Drive after the first sync).
- Code clones/pulls into fast local SSD (`/content/spring_cell`), while all checkpoints, `state.json`, `metrics.json`, and `profiler_summary.txt` persist in `/content/drive/MyDrive/SpringCell_Colab/runs/<run_name>` with `--resume`.
- For private repositories, set `GITHUB_TOKEN` in the Colab environment (e.g., via Colab Secrets) before running Cell 2.

## Documentation

- **[`docs/SPEC_REGISTRY.md`](docs/SPEC_REGISTRY.md)** — Single source of truth mapping every level to its locked version, source/test files, canonical spec (`docs/specs/`), archived drafts (`docs/archive/`), and verified doc-vs-code errata.
