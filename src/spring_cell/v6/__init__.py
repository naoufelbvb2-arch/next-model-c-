"""Level 6A Scalable Zero-Autograd Spring-PC Engine (`v6.0.0-locked`)."""

from .config import BYTE_VOCAB_SIZE, V6_SCHEMA_VERSION, SpringV6Config
from .gated_delta import PredictiveGatedDeltaLayer
from .hourglass import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    SEP_ID,
    ByteStreamTokenizer,
    FastByteDecoder,
    FastByteEncoder,
    FrozenByteNgramSketch,
)
from .network import ChunkStepResult, SpringV6Network
from .spring_moe import (
    EXPERT_ACTIVE,
    EXPERT_DORMANT,
    EXPERT_LOCKED,
    EXPERT_MATURING,
    ContinualSpringMoE,
)
from .springs import (
    RMSNorm,
    SpringMatrix,
    SpringVector,
    clip_matrix_grad,
    clip_token_norm,
    l2_normalize_backward,
    l2_normalize_with_radius,
    silu_forward_and_deriv,
)

__all__ = [
    "BOS_ID",
    "BYTE_OFFSET",
    "BYTE_VOCAB_SIZE",
    "ByteStreamTokenizer",
    "ChunkStepResult",
    "ContinualSpringMoE",
    "EOS_ID",
    "EXPERT_ACTIVE",
    "EXPERT_DORMANT",
    "EXPERT_LOCKED",
    "EXPERT_MATURING",
    "FastByteDecoder",
    "FastByteEncoder",
    "FrozenByteNgramSketch",
    "PAD_ID",
    "PredictiveGatedDeltaLayer",
    "RMSNorm",
    "SEP_ID",
    "SpringMatrix",
    "SpringV6Config",
    "SpringV6Network",
    "SpringVector",
    "V6_SCHEMA_VERSION",
    "clip_matrix_grad",
    "clip_token_norm",
    "l2_normalize_backward",
    "l2_normalize_with_radius",
    "silu_forward_and_deriv",
]
