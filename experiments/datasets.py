"""Streaming UTF-8 byte datasets with strict Train / Held-out Val isolation (`v6.1.0-locked`).

Supports:
  - `HFByteStream`: lazy-imported HuggingFace `datasets` (`streaming=True`) for Colab A100 runs.
  - `OfflineSyntheticStream`: deterministic zero-internet generator for fast local `pytest` verification.

All domains are emitted as untagged raw UTF-8 bytes separated by `<EOS>` (zero domain tags).
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from spring_cell.v6 import PAD_ID, ByteStreamTokenizer

from .config import PhaseSpec

_FORBIDDEN_DOMAIN_TAGS: tuple[str, ...] = ("<TEXT>", "<MATH>", "<CODE>")


def _format_record(record: dict[str, Any], format_kind: str) -> str:
    if format_kind == "text":
        return str(record.get("text") or "").strip()
    if format_kind == "qa":
        q = str(record.get("question") or "").strip()
        a = str(record.get("answer") or "").strip()
        return f"{q}\n{a}".strip()
    if format_kind == "instruction_output":
        ins = str(record.get("instruction") or "").strip()
        out = str(record.get("output") or "").strip()
        return f"{ins}\n{out}".strip()
    raise ValueError(f"Unsupported format_kind: {format_kind!r}.")


def pack_tokens_to_batches(
    tokens: Sequence[int],
    batch_size: int,
    chunk_bytes: int,
    *,
    drop_last: bool = True,
) -> list[torch.Tensor]:
    """Pack a flat byte-ID stream into contiguous `(B, chunk_bytes)` batches preserving lane continuity."""
    total = len(tokens)
    if total < 2:
        raise ValueError(f"Token stream must have length >= 2, got {total}.")

    b_eff = min(batch_size, max(1, total // 2))
    lane_len = total // b_eff
    flat = torch.tensor(tokens[: b_eff * lane_len], dtype=torch.long)
    lanes = flat.view(b_eff, lane_len)

    # Stride (chunk_bytes - 1) overlaps each chunk's last byte as the next chunk's first byte (0 dropped boundary bytes).
    stride = max(1, chunk_bytes - 1)
    batches: list[torch.Tensor] = []
    pos = 0
    while pos + chunk_bytes <= lane_len:
        batches.append(lanes[:, pos : pos + chunk_bytes].clone())
        pos += stride

    if not batches or (not drop_last and pos < lane_len - 1):
        rem = lanes[:, pos:]
        if rem.shape[1] >= 2:
            if rem.shape[1] < chunk_bytes:
                pad = torch.full((b_eff, chunk_bytes - rem.shape[1]), PAD_ID, dtype=torch.long)
                rem = torch.cat([rem, pad], dim=1)
            batches.append(rem.clone())
    return batches


@dataclass(frozen=True)
class PhaseDataset:
    """Materialized, strictly isolated `Train` and `Held-out Val` byte batches for one phase."""

    name: str
    train_tokens: list[int]
    val_tokens: list[int]
    train_batches: list[torch.Tensor]
    val_batches: list[torch.Tensor]
    train_doc_hashes: frozenset[str]
    val_doc_hashes: frozenset[str]
    train_wraps: int


class ByteDomainStream(ABC):
    """Abstract byte-stream builder producing strictly isolated `PhaseDataset` objects."""

    def __init__(self, tokenizer: ByteStreamTokenizer | None = None) -> None:
        self.tokenizer: ByteStreamTokenizer = ByteStreamTokenizer() if tokenizer is None else tokenizer

    @abstractmethod
    def build_phase(
        self,
        phase: PhaseSpec,
        batch_size: int,
        chunk_bytes: int,
        eval_batch_size: int,
        seed: int,
    ) -> PhaseDataset:
        """Build strictly isolated `(train, held_out_val)` byte batches for `phase`."""


def _collect_bytes(
    docs: Iterable[str],
    target_bytes: int,
    tokenizer: ByteStreamTokenizer,
    *,
    exclude_hashes: set[str] | frozenset[str] = frozenset(),
    wrap: bool = False,
) -> tuple[list[int], frozenset[str], int]:
    """Encode untagged UTF-8 documents separated by `<EOS>` up to `target_bytes`, rejecting excluded hashes."""
    tokens: list[int] = []
    seen_hashes: set[str] = set()

    for doc in docs:
        for tag in _FORBIDDEN_DOMAIN_TAGS:
            if tag in doc:
                doc = doc.replace(tag, "")
        doc = doc.strip()
        if not doc:
            continue
        h = hashlib.sha256(doc.encode("utf-8")).hexdigest()
        if h in exclude_hashes:
            continue
        enc = tokenizer.encode(doc, add_bos=False, add_eos=True)
        seen_hashes.add(h)
        tokens.extend(enc)
        if len(tokens) >= target_bytes:
            return tokens[:target_bytes], frozenset(seen_hashes), 0

    wraps = 0
    if wrap and tokens:
        base = list(tokens)
        while len(tokens) < target_bytes:
            wraps += 1
            tokens.extend(base[: target_bytes - len(tokens)])
    if len(tokens) < 2:
        raise ValueError("Source stream yielded fewer than 2 tokens after filtering.")
    return tokens[:target_bytes], frozenset(seen_hashes), wraps


class HFByteStream(ByteDomainStream):
    """HuggingFace `streaming=True` byte loader with strict Val-before-Train zero contamination."""

    def build_phase(
        self,
        phase: PhaseSpec,
        batch_size: int,
        chunk_bytes: int,
        eval_batch_size: int,
        seed: int,
    ) -> PhaseDataset:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "HuggingFace `datasets` is required for live streaming. "
                "Install with `pip install datasets` or pass `--offline-smoke`."
            ) from exc

        def _iter_formatted(ds_iter: Iterable[dict[str, Any]]) -> Iterable[str]:
            for rec in ds_iter:
                text = _format_record(rec, phase.format_kind)
                if text:
                    yield text

        load_kwargs: dict[str, Any] = {"streaming": True}
        if phase.dataset_config is not None:
            load_kwargs["name"] = phase.dataset_config

        if phase.val_split is not None:
            val_ds = load_dataset(phase.dataset_id, split=phase.val_split, **load_kwargs)
            val_tokens, val_hashes, _ = _collect_bytes(
                _iter_formatted(val_ds), phase.val_bytes, self.tokenizer, wrap=False
            )
            train_ds = load_dataset(phase.dataset_id, split=phase.train_split, **load_kwargs)
            train_tokens, train_hashes, wraps = _collect_bytes(
                _iter_formatted(train_ds),
                phase.train_bytes,
                self.tokenizer,
                exclude_hashes=val_hashes,
                wrap=True,
            )
        else:
            # Single-split dataset: carve fixed Held-out Val from the front, then stream Train strictly after.
            stream_iter = iter(_iter_formatted(load_dataset(phase.dataset_id, split=phase.train_split, **load_kwargs)))
            val_tokens, val_hashes, _ = _collect_bytes(stream_iter, phase.val_bytes, self.tokenizer, wrap=False)
            train_tokens, train_hashes, wraps = _collect_bytes(
                stream_iter,
                phase.train_bytes,
                self.tokenizer,
                exclude_hashes=val_hashes,
                wrap=True,
            )

        if not val_hashes.isdisjoint(train_hashes):
            raise RuntimeError(f"Train/Val contamination detected in phase {phase.name!r}.")
        return PhaseDataset(
            name=phase.name,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            train_batches=pack_tokens_to_batches(train_tokens, batch_size, chunk_bytes, drop_last=True),
            val_batches=pack_tokens_to_batches(val_tokens, eval_batch_size, chunk_bytes, drop_last=False),
            train_doc_hashes=train_hashes,
            val_doc_hashes=val_hashes,
            train_wraps=wraps,
        )


_PROSE_ADJ = ("quiet", "silver", "golden", "coastal", "mossy", "gentle", "amber", "ancient", "misty", "bright")
_PROSE_NOUN = ("harbor", "lantern", "village", "baker", "river", "meadow", "bridge", "orchard", "sailor", "valley")
_PROSE_VERB = ("glows", "wanders", "carries", "whispers", "shelters", "watches", "guides", "warms", "crosses", "rests")
_PROSE_TIME = ("at dawn", "each evening", "every autumn", "by twilight", "after rainfall", "before sunrise")
_CODE_FUNCS = ("sum_vals", "max_item", "count_pos", "filter_even", "scale_list", "min_delta", "collect_keys")


def _synth_doc(domain: str, doc_idx: int, rng: random.Random) -> str:
    """Deterministic untagged synthetic document parameterized by unique `doc_idx`."""
    kind = domain.lower()
    if "math" in kind:
        a = rng.randint(10, 95) + (doc_idx % 17)
        b = rng.randint(10, 89)
        c = rng.randint(3, 45)
        s1 = a + b
        s2 = s1 - c
        return (
            f"Problem {doc_idx}: A workshop stores {a} bolts and receives {b} more, then ships {c}.\n"
            f"First add {a} + {b} = {s1}. Then subtract {s1} - {c} = {s2}. Final answer: {s2}\n"
        )
    if "code" in kind:
        fn = f"{_CODE_FUNCS[doc_idx % len(_CODE_FUNCS)]}_{doc_idx}"
        step = rng.randint(1, 9)
        return (
            f"Write a Python helper {fn} that accumulates items with offset {step}.\n"
            f"def {fn}(vals: list[int]) -> int:\n"
            f"    total = {step}\n"
            f"    for x in vals:\n"
            f"        if x >= 0:\n"
            f"            total += x\n"
            f"    return total\n"
        )
    a1, a2 = rng.choice(_PROSE_ADJ), rng.choice(_PROSE_ADJ)
    n1, n2 = rng.choice(_PROSE_NOUN), rng.choice(_PROSE_NOUN)
    v1 = rng.choice(_PROSE_VERB)
    t1 = rng.choice(_PROSE_TIME)
    return (
        f"Chapter {doc_idx}: The {a1} {n1} {v1} beside the {a2} {n2} {t1}, "
        f"while wooden boats rest along the calm stone pier.\n"
    )


class OfflineSyntheticStream(ByteDomainStream):
    """Deterministic zero-internet byte stream with disjoint Val and Train document ranges."""

    def build_phase(
        self,
        phase: PhaseSpec,
        batch_size: int,
        chunk_bytes: int,
        eval_batch_size: int,
        seed: int,
    ) -> PhaseDataset:
        phase_salt = int(hashlib.sha256(phase.name.encode("utf-8")).hexdigest()[:8], 16)
        rng_val = random.Random(seed ^ phase_salt ^ 0x1111)
        rng_train = random.Random(seed ^ phase_salt ^ 0x2222)

        def _val_gen() -> Iterable[str]:
            idx = 0
            while True:
                yield _synth_doc(phase.name, idx, rng_val)
                idx += 1

        val_tokens, val_hashes, _ = _collect_bytes(_val_gen(), phase.val_bytes, self.tokenizer, wrap=False)
        train_start_idx = len(val_hashes) + 1000

        def _train_gen() -> Iterable[str]:
            idx = train_start_idx
            while True:
                yield _synth_doc(phase.name, idx, rng_train)
                idx += 1

        train_tokens, train_hashes, wraps = _collect_bytes(
            _train_gen(),
            phase.train_bytes,
            self.tokenizer,
            exclude_hashes=val_hashes,
            wrap=False,
        )
        if not val_hashes.isdisjoint(train_hashes):
            raise RuntimeError(f"Offline Train/Val contamination in phase {phase.name!r}.")
        return PhaseDataset(
            name=phase.name,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            train_batches=pack_tokens_to_batches(train_tokens, batch_size, chunk_bytes, drop_last=True),
            val_batches=pack_tokens_to_batches(val_tokens, eval_batch_size, chunk_bytes, drop_last=False),
            train_doc_hashes=train_hashes,
            val_doc_hashes=val_hashes,
            train_wraps=wraps,
        )
