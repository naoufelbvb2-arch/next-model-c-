"""Vocabulary and isolated TokenEncoder interfaces for Level 5A Micro-Language Spring-PC (v5.0.0-locked).

Strictly isolated from Levels 1, 2, 4A, and 4B. Provides:
  - `LanguageVocab`: bidirectional token <-> integer ID mapping with standard special & domain markers.
  - `TokenEncoder`: clean abstract interface for mapping token IDs to float64 input vectors.
  - `OneHotTokenEncoder`: orthogonal identity encoder (E = I_V) used in Level 5A, leaving the
    interface open for `FixedProjectionEncoder` in Level 5C without altering layer equations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

PAD_TOKEN: str = "<PAD>"
BOS_TOKEN: str = "<BOS>"
EOS_TOKEN: str = "<EOS>"
TEXT_DOMAIN_TOKEN: str = "<TEXT>"
MATH_DOMAIN_TOKEN: str = "<MATH>"
CODE_DOMAIN_TOKEN: str = "<CODE>"

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN)
MIN_VOCAB_SIZE: int = 2


class LanguageVocab:
    """Bidirectional deterministic vocabulary mapping symbolic tokens to IDs in [0, V - 1]."""

    def __init__(self, tokens: Sequence[str]) -> None:
        if len(tokens) < MIN_VOCAB_SIZE:
            raise ValueError(
                f"LanguageVocab requires at least {MIN_VOCAB_SIZE} tokens, got {len(tokens)}."
            )
        ordered: list[str] = []
        seen: set[str] = set()
        for idx, tok in enumerate(tokens):
            if not isinstance(tok, str) or len(tok) == 0:
                raise ValueError(f"Token at index {idx} must be a non-empty str, got {tok!r}.")
            if tok in seen:
                raise ValueError(f"Duplicate token {tok!r} in vocabulary.")
            seen.add(tok)
            ordered.append(tok)

        self._id_to_token: tuple[str, ...] = tuple(ordered)
        self._token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(ordered)}

    @classmethod
    def from_corpus(
        cls,
        sequences: Sequence[Sequence[str]],
        specials: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> LanguageVocab:
        """Build a deterministic vocabulary placing `specials` first followed by corpus tokens in appearance order."""
        ordered: list[str] = []
        seen: set[str] = set()
        for tok in specials:
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        for seq in sequences:
            for tok in seq:
                if tok not in seen:
                    seen.add(tok)
                    ordered.append(tok)
        return cls(ordered)

    def __len__(self) -> int:
        return len(self._id_to_token)

    @property
    def size(self) -> int:
        return len(self._id_to_token)

    @property
    def tokens(self) -> tuple[str, ...]:
        return self._id_to_token

    @property
    def pad_id(self) -> int | None:
        return self._token_to_id.get(PAD_TOKEN)

    @property
    def bos_id(self) -> int | None:
        return self._token_to_id.get(BOS_TOKEN)

    @property
    def eos_id(self) -> int | None:
        return self._token_to_id.get(EOS_TOKEN)

    def __contains__(self, token: object) -> bool:
        return isinstance(token, str) and token in self._token_to_id

    def token_to_id(self, token: str) -> int:
        if not isinstance(token, str):
            raise TypeError(f"token must be a str, got {type(token).__name__}.")
        if token not in self._token_to_id:
            raise KeyError(f"Unknown token {token!r}.")
        return self._token_to_id[token]

    def id_to_token(self, token_id: int) -> str:
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}.")
        idx = int(token_id)
        if not (0 <= idx < len(self._id_to_token)):
            raise IndexError(f"token_id {idx} out of bounds for vocab size {len(self._id_to_token)}.")
        return self._id_to_token[idx]

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        return [self.token_to_id(tok) for tok in tokens]

    def decode_ids(self, ids: Sequence[int]) -> list[str]:
        return [self.id_to_token(i) for i in ids]

    def to_dict(self) -> dict[str, object]:
        return {"tokens": list(self._id_to_token)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> LanguageVocab:
        raw_tokens = data.get("tokens")
        if not isinstance(raw_tokens, list):
            raise ValueError("Serialized vocab must contain a list under key 'tokens'.")
        return cls(raw_tokens)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LanguageVocab):
            return NotImplemented
        return self._id_to_token == other._id_to_token


class TokenEncoder(ABC):
    """Abstract interface mapping discrete token IDs to float64 vectors."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Number of discrete token IDs supported by this encoder."""

    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Dimensionality of the encoded float64 input vector."""

    @property
    @abstractmethod
    def encoder_type(self) -> str:
        """Canonical serialization tag identifying this encoder implementation."""

    @abstractmethod
    def encode(self, token_id: int) -> NDArray[np.float64]:
        """Encode a single discrete token ID into a finite 1D float64 vector."""


class OneHotTokenEncoder(TokenEncoder):
    """Orthogonal one-hot encoder (E = I_V) guaranteeing zero cross-token interference (Level 5A)."""

    ENCODER_TAG: str = "one_hot"

    def __init__(self, vocab_size: int) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < MIN_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be an int >= {MIN_VOCAB_SIZE}, got {vocab_size!r}."
            )
        self._vocab_size: int = vocab_size
        self._eye: NDArray[np.float64] = np.eye(vocab_size, dtype=np.float64)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def embed_dim(self) -> int:
        return self._vocab_size

    @property
    def encoder_type(self) -> str:
        return self.ENCODER_TAG

    def encode(self, token_id: int) -> NDArray[np.float64]:
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}.")
        idx = int(token_id)
        if not (0 <= idx < self._vocab_size):
            raise ValueError(f"token_id {idx} out of bounds for vocab_size={self._vocab_size}.")
        return self._eye[idx].copy()
