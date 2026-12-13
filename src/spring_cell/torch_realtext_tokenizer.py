"""Level 5C Byte-Level UTF-8 Tokenizer, Subspace-Orthogonal Fixed Projection Encoder, & TextBatcher (v5.3.0-locked).

Strictly isolated from Levels 1, 2, 4A, 4B, 5A, and 5B. Enforces the Strict Zero-Autograd Contract:
  - All PyTorch tensors created with `requires_grad=False` under `torch.no_grad()`.
  - Zero usage of `nn.Parameter`, `.backward()`, or `torch.autograd.grad()`.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

# Special control and domain token definitions (IDs 0..7; raw UTF-8 bytes occupy 8..263).
PAD_TOKEN: str = "<PAD>"
BOS_TOKEN: str = "<BOS>"
EOS_TOKEN: str = "<EOS>"
TEXT_TOKEN: str = "<TEXT>"
MATH_TOKEN: str = "<MATH>"
CODE_TOKEN: str = "<CODE>"
SYS_TOKEN: str = "<SYS>"
USR_TOKEN: str = "<USR>"

CONTROL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    TEXT_TOKEN,
    MATH_TOKEN,
    CODE_TOKEN,
    SYS_TOKEN,
    USR_TOKEN,
)
NUM_CONTROL_TOKENS: int = len(CONTROL_TOKENS)
NUM_BYTE_TOKENS: int = 256
BYTE_LEVEL_VOCAB_SIZE: int = NUM_CONTROL_TOKENS + NUM_BYTE_TOKENS  # 264


class TextTokenizer(ABC):
    """Swappable tokenizer interface (allows future BPE drop-in without modifying network math)."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Total vocabulary size V."""

    @property
    @abstractmethod
    def pad_id(self) -> int | None:
        """Token ID for padding, or None when padding is disabled."""

    @property
    @abstractmethod
    def bos_id(self) -> int | None:
        """Token ID for beginning-of-sequence, or None."""

    @property
    @abstractmethod
    def eos_id(self) -> int | None:
        """Token ID for end-of-sequence, or None."""

    @property
    @abstractmethod
    def tokenizer_type(self) -> str:
        """Serialization tag identifying the concrete tokenizer implementation."""

    @abstractmethod
    def token_to_id(self, token: str) -> int:
        """Map a known special or single-token string to its integer ID."""

    @abstractmethod
    def encode(
        self,
        text: str,
        domain_token: str | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode UTF-8 text into integer token IDs."""

    @abstractmethod
    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        """Decode integer token IDs back into a UTF-8 string."""

    @abstractmethod
    def to_dict(self) -> dict[str, object]:
        """Serialize tokenizer metadata into a JSON-safe dictionary."""


class ByteLevelTokenizer(TextTokenizer):
    """Zero-<UNK> Byte-Level UTF-8 tokenizer (V = 264: IDs 0..7 control/domain, 8..263 raw bytes)."""

    TOKENIZER_TAG: str = "byte_level_utf8"

    def __init__(self) -> None:
        self._special_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(CONTROL_TOKENS)}
        self._id_to_special: dict[int, str] = {idx: tok for idx, tok in enumerate(CONTROL_TOKENS)}

    @property
    def vocab_size(self) -> int:
        return BYTE_LEVEL_VOCAB_SIZE

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def tokenizer_type(self) -> str:
        return self.TOKENIZER_TAG

    def token_to_id(self, token: str) -> int:
        if not isinstance(token, str):
            raise TypeError(f"token must be a str, got {type(token).__name__}.")
        if token in self._special_to_id:
            return self._special_to_id[token]
        raw = token.encode("utf-8")
        if len(raw) == 1:
            return NUM_CONTROL_TOKENS + int(raw[0])
        raise KeyError(f"Unknown single token {token!r}; use encode() for multi-byte strings.")

    def id_to_token(self, token_id: int) -> str:
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}.")
        idx = int(token_id)
        if not (0 <= idx < BYTE_LEVEL_VOCAB_SIZE):
            raise ValueError(f"token_id {idx} out of range [0, {BYTE_LEVEL_VOCAB_SIZE - 1}].")
        if idx < NUM_CONTROL_TOKENS:
            return self._id_to_special[idx]
        return f"<BYTE_{idx - NUM_CONTROL_TOKENS:02X}>"

    def encode(
        self,
        text: str,
        domain_token: str | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}.")
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        if domain_token is not None:
            if domain_token not in self._special_to_id:
                raise ValueError(
                    f"domain_token must be one of {CONTROL_TOKENS}, got {domain_token!r}."
                )
            ids.append(self._special_to_id[domain_token])
        raw_bytes = text.encode("utf-8")
        ids.extend(NUM_CONTROL_TOKENS + b for b in raw_bytes)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in token_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, (int, np.integer)):
                raise TypeError(f"token_ids must contain ints, got {type(raw_id).__name__}.")
            tid = int(raw_id)
            if not (0 <= tid < BYTE_LEVEL_VOCAB_SIZE):
                raise ValueError(f"token_id {tid} out of range [0, {BYTE_LEVEL_VOCAB_SIZE - 1}].")
            if tid < NUM_CONTROL_TOKENS:
                if not skip_special:
                    _flush_bytes()
                    parts.append(self._id_to_special[tid])
            else:
                byte_buf.append(tid - NUM_CONTROL_TOKENS)

        _flush_bytes()
        return "".join(parts)

    def to_dict(self) -> dict[str, object]:
        return {
            "tokenizer_type": self.TOKENIZER_TAG,
            "vocab_size": BYTE_LEVEL_VOCAB_SIZE,
            "control_tokens": list(CONTROL_TOKENS),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ByteLevelTokenizer:
        if data.get("tokenizer_type") != cls.TOKENIZER_TAG:
            raise ValueError(f"Unsupported tokenizer_type {data.get('tokenizer_type')!r}.")
        if int(data.get("vocab_size", -1)) != BYTE_LEVEL_VOCAB_SIZE:  # type: ignore[arg-type]
            raise ValueError(f"Expected vocab_size={BYTE_LEVEL_VOCAB_SIZE}, got {data.get('vocab_size')!r}.")
        return cls()


class SimpleVocabTokenizer(TextTokenizer):
    """Lightweight discrete-token adapter (used for Level 5B One-Hot parity tests)."""

    TOKENIZER_TAG: str = "simple_vocab"

    def __init__(
        self,
        tokens: Sequence[str],
        pad_token: str | None = None,
        bos_token: str | None = None,
        eos_token: str | None = "<EOS>",
    ) -> None:
        if len(tokens) < 2:
            raise ValueError("tokens must contain at least 2 distinct tokens.")
        if len(set(tokens)) != len(tokens):
            raise ValueError("tokens must be unique.")
        self._tokens: tuple[str, ...] = tuple(str(t) for t in tokens)
        self._tok_to_id: dict[str, int] = {t: i for i, t in enumerate(self._tokens)}
        self._pad_id: int | None = self._tok_to_id.get(pad_token) if pad_token is not None else None
        self._bos_id: int | None = self._tok_to_id.get(bos_token) if bos_token is not None else None
        self._eos_id: int | None = self._tok_to_id.get(eos_token) if eos_token is not None else None

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @property
    def pad_id(self) -> int | None:
        return self._pad_id

    @property
    def bos_id(self) -> int | None:
        return self._bos_id

    @property
    def eos_id(self) -> int | None:
        return self._eos_id

    @property
    def tokenizer_type(self) -> str:
        return self.TOKENIZER_TAG

    def token_to_id(self, token: str) -> int:
        if token not in self._tok_to_id:
            raise KeyError(f"Token {token!r} not in vocabulary.")
        return self._tok_to_id[token]

    def encode(
        self,
        text: str,
        domain_token: str | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        if add_bos and self._bos_id is not None:
            ids.append(self._bos_id)
        if domain_token is not None:
            ids.append(self.token_to_id(domain_token))
        for tok in text.split():
            ids.append(self.token_to_id(tok))
        if add_eos and self._eos_id is not None:
            ids.append(self._eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        skip_ids = {x for x in (self._pad_id, self._bos_id, self._eos_id) if x is not None}
        out: list[str] = []
        for raw_id in token_ids:
            tid = int(raw_id)
            if skip_special and tid in skip_ids:
                continue
            out.append(self._tokens[tid])
        return " ".join(out)

    def to_dict(self) -> dict[str, object]:
        return {
            "tokenizer_type": self.TOKENIZER_TAG,
            "tokens": list(self._tokens),
            "pad_id": self._pad_id,
            "bos_id": self._bos_id,
            "eos_id": self._eos_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SimpleVocabTokenizer:
        if data.get("tokenizer_type") != cls.TOKENIZER_TAG:
            raise ValueError(f"Unsupported tokenizer_type {data.get('tokenizer_type')!r}.")
        tokens = [str(t) for t in data["tokens"]]  # type: ignore[union-attr]
        pad_id = data.get("pad_id")
        bos_id = data.get("bos_id")
        eos_id = data.get("eos_id")
        return cls(
            tokens=tokens,
            pad_token=tokens[int(pad_id)] if pad_id is not None else None,  # type: ignore[arg-type]
            bos_token=tokens[int(bos_id)] if bos_id is not None else None,  # type: ignore[arg-type]
            eos_token=tokens[int(eos_id)] if eos_id is not None else None,  # type: ignore[arg-type]
        )


def tokenizer_from_dict(data: dict[str, object]) -> TextTokenizer:
    """Reconstruct a `TextTokenizer` from serialized metadata."""
    tag = data.get("tokenizer_type")
    if tag == ByteLevelTokenizer.TOKENIZER_TAG:
        return ByteLevelTokenizer.from_dict(data)
    if tag == SimpleVocabTokenizer.TOKENIZER_TAG:
        return SimpleVocabTokenizer.from_dict(data)
    raise ValueError(f"Unsupported tokenizer_type {tag!r}.")


# -- Frozen Zero-Autograd PyTorch Token Encoders (Section 2.2) ---------------


class TorchTokenEncoder(ABC):
    """Frozen token-to-vector encoder producing `requires_grad=False` tensors on CPU or CUDA."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Vocabulary size V."""

    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Output vector dimension d."""

    @property
    @abstractmethod
    def encoder_type(self) -> str:
        """Serialization tag."""

    @property
    @abstractmethod
    def is_one_hot(self) -> bool:
        """True iff encoder is exact one-hot (triggers Level 5B clipped onset trace)."""

    @property
    @abstractmethod
    def fingerprint_sha256(self) -> str:
        """Canonical float64 SHA-256 fingerprint of the frozen projection matrix."""

    @property
    @abstractmethod
    def weight_matrix(self) -> torch.Tensor:
        """Frozen `(V, d)` projection tensor (`requires_grad=False`)."""

    @abstractmethod
    def encode_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup frozen embeddings for integer tensor `token_ids` of arbitrary shape `(*,)`."""

    @abstractmethod
    def to(self, device: torch.device | str, dtype: torch.dtype) -> TorchTokenEncoder:
        """Return an equivalent encoder placed on `(device, dtype)`."""

    @abstractmethod
    def to_dict(self) -> dict[str, object]:
        """Serialize encoder specification including canonical SHA-256 fingerprint."""


def _sha256_f64_matrix(mat: np.ndarray) -> str:
    canonical = np.ascontiguousarray(mat, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


class OneHotTorchEncoder(TorchTokenEncoder):
    """Frozen identity encoder `E = I_V` for exact `< 1e-12` Level 5B golden parity."""

    ENCODER_TAG: str = "one_hot_torch"

    @torch.no_grad()
    def __init__(
        self,
        vocab_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 2:
            raise ValueError(f"vocab_size must be an int >= 2, got {vocab_size!r}.")
        self._vocab_size: int = vocab_size
        self._device: torch.device = torch.device(device)
        self._dtype: torch.dtype = dtype

        mat_f64 = np.eye(vocab_size, dtype=np.float64)
        self._fingerprint: str = _sha256_f64_matrix(mat_f64)
        self._matrix: torch.Tensor = torch.tensor(
            mat_f64, device=self._device, dtype=self._dtype, requires_grad=False
        )

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def embed_dim(self) -> int:
        return self._vocab_size

    @property
    def encoder_type(self) -> str:
        return self.ENCODER_TAG

    @property
    def is_one_hot(self) -> bool:
        return True

    @property
    def fingerprint_sha256(self) -> str:
        return self._fingerprint

    @property
    def weight_matrix(self) -> torch.Tensor:
        return self._matrix

    @torch.no_grad()
    def encode_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        idx = token_ids.to(device=self._device, dtype=torch.long)
        return self._matrix.index_select(0, idx.reshape(-1)).reshape(*idx.shape, self._vocab_size)

    def to(self, device: torch.device | str, dtype: torch.dtype) -> OneHotTorchEncoder:
        return OneHotTorchEncoder(self._vocab_size, device=device, dtype=dtype)

    def to_dict(self) -> dict[str, object]:
        return {
            "encoder_type": self.ENCODER_TAG,
            "vocab_size": self._vocab_size,
            "embed_dim": self._vocab_size,
            "fingerprint_sha256": self._fingerprint,
        }


class FixedProjectionEncoder(TorchTokenEncoder):
    """Frozen Subspace-Orthogonal Fixed Projection Encoder (`V = 264 -> d = 64`, Section 2.2).

    Block structure of frozen matrix `E` in `R^(V x d)`:
      - Control/domain subspace (`rows 0..n_control-1`, `cols 0..n_control-1`):
        exact QR-orthogonal matrix `Q` (`Q^T Q = I`), zeros in `cols n_control..d-1`.
      - Byte/content subspace (`rows n_control..V-1`, `cols n_control..d-1`):
        deterministic unit-norm vectors (`||E_v||_2 = 1.0`), zeros in `cols 0..n_control-1`.

    Guarantees bitwise `0.0` dot product between every control/domain token and every byte token,
    and deterministic cross-device SHA-256 verification.
    """

    ENCODER_TAG: str = "fixed_projection_orthogonal"

    @torch.no_grad()
    def __init__(
        self,
        vocab_size: int = BYTE_LEVEL_VOCAB_SIZE,
        embed_dim: int = 64,
        n_control: int = NUM_CONTROL_TOKENS,
        proj_seed: int = 20265300,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 2:
            raise ValueError(f"vocab_size must be an int >= 2, got {vocab_size!r}.")
        if isinstance(n_control, bool) or not isinstance(n_control, int) or n_control < 1:
            raise ValueError(f"n_control must be an int >= 1, got {n_control!r}.")
        if n_control >= vocab_size:
            raise ValueError(f"n_control ({n_control}) must be < vocab_size ({vocab_size}).")
        if isinstance(embed_dim, bool) or not isinstance(embed_dim, int) or embed_dim <= n_control:
            raise ValueError(f"embed_dim ({embed_dim}) must be an int > n_control ({n_control}).")
        if isinstance(proj_seed, bool) or not isinstance(proj_seed, int):
            raise TypeError(f"proj_seed must be an int, got {type(proj_seed).__name__}.")

        self._vocab_size: int = vocab_size
        self._embed_dim: int = embed_dim
        self._n_control: int = n_control
        self._proj_seed: int = proj_seed
        self._device: torch.device = torch.device(device)
        self._dtype: torch.dtype = dtype

        mat_f64 = self._build_canonical_matrix(vocab_size, embed_dim, n_control, proj_seed)
        self._fingerprint: str = _sha256_f64_matrix(mat_f64)
        self._matrix: torch.Tensor = torch.tensor(
            mat_f64, device=self._device, dtype=self._dtype, requires_grad=False
        )

    @staticmethod
    def _build_canonical_matrix(
        vocab_size: int,
        embed_dim: int,
        n_control: int,
        proj_seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(proj_seed)
        mat = np.zeros((vocab_size, embed_dim), dtype=np.float64)

        # 1. Control/domain block: QR-orthonormal matrix Q in cols [0..n_control-1].
        raw_ctrl = rng.standard_normal(size=(n_control, n_control)).astype(np.float64)
        q_mat, r_mat = np.linalg.qr(raw_ctrl)
        signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
        q_mat = q_mat * signs[None, :]
        q_mat = q_mat / np.linalg.norm(q_mat, axis=1, keepdims=True)
        mat[:n_control, :n_control] = q_mat

        # 2. Byte/content block: unit-norm random vectors strictly inside cols [n_control..d-1].
        n_bytes = vocab_size - n_control
        byte_dim = embed_dim - n_control
        raw_bytes = rng.standard_normal(size=(n_bytes, byte_dim)).astype(np.float64)
        norms = np.linalg.norm(raw_bytes, axis=1, keepdims=True)
        mat[n_control:, n_control:] = raw_bytes / np.maximum(norms, 1e-12)
        return mat

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def n_control(self) -> int:
        return self._n_control

    @property
    def proj_seed(self) -> int:
        return self._proj_seed

    @property
    def encoder_type(self) -> str:
        return self.ENCODER_TAG

    @property
    def is_one_hot(self) -> bool:
        return False

    @property
    def fingerprint_sha256(self) -> str:
        return self._fingerprint

    @property
    def weight_matrix(self) -> torch.Tensor:
        return self._matrix

    @torch.no_grad()
    def encode_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        idx = token_ids.to(device=self._device, dtype=torch.long)
        return self._matrix.index_select(0, idx.reshape(-1)).reshape(*idx.shape, self._embed_dim)

    def to(self, device: torch.device | str, dtype: torch.dtype) -> FixedProjectionEncoder:
        return FixedProjectionEncoder(
            vocab_size=self._vocab_size,
            embed_dim=self._embed_dim,
            n_control=self._n_control,
            proj_seed=self._proj_seed,
            device=device,
            dtype=dtype,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "encoder_type": self.ENCODER_TAG,
            "vocab_size": self._vocab_size,
            "embed_dim": self._embed_dim,
            "n_control": self._n_control,
            "proj_seed": self._proj_seed,
            "fingerprint_sha256": self._fingerprint,
        }


def encoder_from_dict(
    data: dict[str, object],
    device: torch.device | str,
    dtype: torch.dtype,
) -> TorchTokenEncoder:
    """Reconstruct a `TorchTokenEncoder` and strictly verify its canonical SHA-256 fingerprint."""
    tag = data.get("encoder_type")
    expected_fp = data.get("fingerprint_sha256")
    if not isinstance(expected_fp, str) or not expected_fp:
        raise ValueError("Encoder checkpoint metadata is missing a valid 'fingerprint_sha256'.")

    if tag == OneHotTorchEncoder.ENCODER_TAG:
        enc: TorchTokenEncoder = OneHotTorchEncoder(
            vocab_size=int(data["vocab_size"]),  # type: ignore[arg-type]
            device=device,
            dtype=dtype,
        )
    elif tag == FixedProjectionEncoder.ENCODER_TAG:
        enc = FixedProjectionEncoder(
            vocab_size=int(data["vocab_size"]),  # type: ignore[arg-type]
            embed_dim=int(data["embed_dim"]),  # type: ignore[arg-type]
            n_control=int(data["n_control"]),  # type: ignore[arg-type]
            proj_seed=int(data["proj_seed"]),  # type: ignore[arg-type]
            device=device,
            dtype=dtype,
        )
    else:
        raise ValueError(f"Unsupported encoder_type {tag!r}.")

    if enc.fingerprint_sha256 != expected_fp:
        raise ValueError(
            f"FixedProjectionEncoder SHA-256 mismatch: expected {expected_fp}, "
            f"reconstructed {enc.fingerprint_sha256}."
        )
    return enc


# -- Lightweight Streaming TextBatcher (Section 4.3) -------------------------


class TextBatcher:
    """Collate prompt/completion pairs, JSONL files, or raw UTF-8 text into padded `(token_ids, loss_mask)` batches."""

    def __init__(
        self,
        tokenizer: TextTokenizer,
        batch_size: int = 8,
        max_seq_len: int | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if not isinstance(tokenizer, TextTokenizer):
            raise TypeError(f"tokenizer must be a TextTokenizer, got {type(tokenizer).__name__}.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}.")
        if max_seq_len is not None and (
            isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 2
        ):
            raise ValueError(f"max_seq_len must be None or an int >= 2, got {max_seq_len!r}.")

        self._tokenizer: TextTokenizer = tokenizer
        self._batch_size: int = batch_size
        self._max_seq_len: int | None = max_seq_len
        self._device: torch.device = torch.device(device)

    @property
    def tokenizer(self) -> TextTokenizer:
        return self._tokenizer

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def max_seq_len(self) -> int | None:
        return self._max_seq_len

    @property
    def device(self) -> torch.device:
        return self._device

    @torch.no_grad()
    def collate_id_sequences(
        self,
        sequences: Sequence[tuple[Sequence[int], int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad `(full_token_ids, loss_start_idx)` pairs into `(token_ids, loss_mask)` of shape `(B, T_max)`."""
        if len(sequences) == 0:
            raise ValueError("sequences must be non-empty.")

        pad_val = 0 if self._tokenizer.pad_id is None else int(self._tokenizer.pad_id)
        trimmed: list[tuple[list[int], int]] = []
        max_len = 0
        for raw_ids, loss_start in sequences:
            seq = [int(t) for t in raw_ids]
            if self._max_seq_len is not None and len(seq) > self._max_seq_len:
                seq = seq[: self._max_seq_len]
            if len(seq) < 2:
                raise ValueError(f"Each sequence must have length >= 2, got {len(seq)}.")
            ls = max(1, min(int(loss_start), len(seq)))
            trimmed.append((seq, ls))
            max_len = max(max_len, len(seq))

        b_size = len(trimmed)
        token_ids = torch.full(
            (b_size, max_len), pad_val, dtype=torch.long, device=self._device, requires_grad=False
        )
        loss_mask = torch.zeros(
            (b_size, max_len), dtype=torch.bool, device=self._device, requires_grad=False
        )
        for b_idx, (seq, ls) in enumerate(trimmed):
            seq_len = len(seq)
            token_ids[b_idx, :seq_len] = torch.tensor(
                seq, dtype=torch.long, device=self._device, requires_grad=False
            )
            if ls < seq_len:
                loss_mask[b_idx, ls:seq_len] = True

        return token_ids, loss_mask

    @torch.no_grad()
    def collate_pairs(
        self,
        pairs: Sequence[tuple[str, str] | tuple[str, str, str | None]],
        add_eos: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(prompt, completion[, domain_token])` pairs into padded `(token_ids, loss_mask)`."""
        id_seqs: list[tuple[list[int], int]] = []
        for item in pairs:
            if len(item) == 2:
                prompt, completion = item
                domain_tok: str | None = None
            elif len(item) == 3:
                prompt, completion, domain_tok = item
            else:
                raise ValueError("Each pair must be (prompt, completion) or (prompt, completion, domain).")
            p_ids = self._tokenizer.encode(prompt, domain_token=domain_tok)
            c_ids = self._tokenizer.encode(completion, add_eos=add_eos)
            id_seqs.append((p_ids + c_ids, len(p_ids)))
        return self.collate_id_sequences(id_seqs)

    def iter_pairs(
        self,
        pairs: Sequence[tuple[str, str] | tuple[str, str, str | None]],
        shuffle: bool = False,
        seed: int = 0,
        add_eos: bool = True,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield padded `(token_ids, loss_mask)` mini-batches from in-memory `(prompt, completion[, domain])` pairs."""
        indices = np.arange(len(pairs), dtype=np.int64)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)
        for start in range(0, len(indices), self._batch_size):
            chunk_idx = indices[start : start + self._batch_size]
            batch_items = [pairs[int(i)] for i in chunk_idx]
            yield self.collate_pairs(batch_items, add_eos=add_eos)

    def from_jsonl(
        self,
        filepath: str | Path,
        shuffle: bool = False,
        seed: int = 0,
        add_eos: bool = True,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Stream JSONL records `{"prompt": ..., "completion": ..., "domain": ...}` into padded batches."""
        path = Path(filepath)
        records: list[tuple[str, str, str | None]] = []
        with open(path, "r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if "prompt" not in obj or "completion" not in obj:
                    raise ValueError(
                        f"JSONL line {line_no} in {path} must contain 'prompt' and 'completion'."
                    )
                domain_raw = obj.get("domain")
                domain_val = None if domain_raw is None else str(domain_raw)
                records.append((str(obj["prompt"]), str(obj["completion"]), domain_val))
        yield from self.iter_pairs(records, shuffle=shuffle, seed=seed, add_eos=add_eos)

    def from_text_file(
        self,
        filepath: str | Path,
        domain_token: str | None = None,
        chunk_bytes: int = 64,
        shuffle: bool = False,
        seed: int = 0,
        add_eos: bool = True,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Stream a raw UTF-8 text file in non-empty line/byte chunks into padded `(token_ids, loss_mask)` batches."""
        if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 2:
            raise ValueError(f"chunk_bytes must be an int >= 2, got {chunk_bytes!r}.")
        path = Path(filepath)
        raw_text = path.read_text(encoding="utf-8")
        encoded_all = self._tokenizer.encode(raw_text, domain_token=None, add_eos=False)

        prefix: list[int] = (
            [self._tokenizer.token_to_id(domain_token)] if domain_token is not None else []
        )
        suffix: list[int] = (
            [int(self._tokenizer.eos_id)]
            if add_eos and self._tokenizer.eos_id is not None
            else []
        )

        seqs: list[tuple[list[int], int]] = []
        for start in range(0, len(encoded_all), chunk_bytes):
            chunk = encoded_all[start : start + chunk_bytes]
            if not chunk:
                continue
            full = prefix + chunk + suffix
            if len(full) >= 2:
                loss_start = max(1, len(prefix))
                seqs.append((full, loss_start))

        indices = np.arange(len(seqs), dtype=np.int64)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)
        for start in range(0, len(indices), self._batch_size):
            chunk_idx = indices[start : start + self._batch_size]
            yield self.collate_id_sequences([seqs[int(i)] for i in chunk_idx])
