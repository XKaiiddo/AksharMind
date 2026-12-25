"""Model configuration.

The defaults describe the flagship ~100M configuration used throughout the
guide.  Smaller configurations live in ``configs/`` and use exactly the same
code path, so a toy run on a laptop and a serious run on a GPU differ only in
numbers -- not in architecture.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Hyper-parameters for a decoder-only Transformer.

    Attributes:
        vocab_size: Number of token IDs the embedding table must hold. This
            must match the tokenizer exactly, including special tokens.
        hidden_size: Width of the residual stream (``d_model``).
        num_layers: Number of Transformer blocks.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value heads. Fewer KV heads than query
            heads is Grouped-Query Attention (GQA); it shrinks the KV cache
            used during generation.
        intermediate_size: Width of the SwiGLU feed-forward network.
        max_seq_len: Maximum positions the model is built for. Training uses
            sequences up to this length; generation never exceeds it.
        rope_theta: Base frequency for Rotary Position Embeddings (RoPE).
        norm_eps: Epsilon inside RMSNorm.
        dropout: Dropout probability. Modern pretraining usually uses 0.0
            because the data is seen roughly once; keep 0.0 unless you are
            deliberately overfitting a tiny corpus.
        tie_embeddings: Share the input embedding and output (LM head) weight.
            Strongly recommended below ~1B parameters.
        qk_norm: Apply RMSNorm to queries and keys before RoPE. Improves
            training stability at large learning rates.
        num_experts: Feed-forward experts per layer. 1 = dense model.
            More experts = Mixture-of-Experts (MoE): total parameters grow,
            but each token only computes ``experts_per_token`` experts.
        experts_per_token: Top-k experts routed per token (MoE only).
        rope_scaling_factor: Position-interpolation factor for longer
            context experiments. 1.0 = no scaling. Scaling alone does not
            create long-context ability; fine-tune and evaluate (see docs).
    """

    vocab_size: int = 32768
    hidden_size: int = 576
    num_layers: int = 24
    num_heads: int = 9
    num_kv_heads: int = 3
    intermediate_size: int = 1408
    max_seq_len: int = 2048
    rope_theta: float = 100000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    num_experts: int = 1
    experts_per_token: int = 1
    rope_scaling_factor: float = 1.0

    def __post_init__(self) -> None:
        positive = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "intermediate_size": self.intermediate_size,
            "max_seq_len": self.max_seq_len,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads}) for GQA"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for RoPE; "
                "change hidden_size or num_heads"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if not 1 <= self.experts_per_token <= self.num_experts:
            raise ValueError(
                "experts_per_token must be in [1, num_experts], got "
                f"{self.experts_per_token} with num_experts={self.num_experts}"
            )
        if self.rope_scaling_factor <= 0:
            raise ValueError(
                f"rope_scaling_factor must be positive, got {self.rope_scaling_factor}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def kv_groups(self) -> int:
        """How many query heads share one KV head."""
        return self.num_heads // self.num_kv_heads

    def parameter_count(self) -> int:
        """Exact parameter count, computed without building the model.

        Keeping this formula next to the config lets the guide, the tests and
        the CLI all agree on one number. ``tests/test_model.py`` asserts it
        equals the real ``sum(p.numel() for p in model.parameters())``.
        """
        d = self.hidden_size
        head_dim = self.head_dim
        embedding = self.vocab_size * d
        # Q: d -> num_heads*head_dim (= d). K/V: d -> num_kv_heads*head_dim.
        attention = d * d + 2 * d * self.num_kv_heads * head_dim + d * d
        if self.qk_norm:
            attention += 2 * head_dim  # q_norm + k_norm weights
        # SwiGLU has three matrices: gate, up, down. MoE repeats that per
        # expert and adds a router matrix (hidden -> num_experts).
        mlp = self.num_experts * 3 * d * self.intermediate_size
        if self.num_experts > 1:
            mlp += d * self.num_experts
        norms = 2 * d  # pre-attention norm + pre-MLP norm
        per_layer = attention + mlp + norms
        total = embedding + self.num_layers * per_layer + d  # final norm
        if not self.tie_embeddings:
            total += embedding  # separate LM head
        return total

    def active_parameter_count(self) -> int:
        """Parameters actually computed per token (MoE routes sparsely).

        For a dense model this equals ``parameter_count()``. For MoE it
        counts only ``experts_per_token`` experts per layer, which is why
        MoE models are described as e.g. "198M total / 64M active".
        """
        if self.num_experts == 1:
            return self.parameter_count()
        d = self.hidden_size
        inactive = (self.num_experts - self.experts_per_token) * 3 * d * self.intermediate_size
        return self.parameter_count() - self.num_layers * inactive

    def kv_cache_bytes_per_token(self, bytes_per_value: int = 2) -> int:
        """KV-cache size for one token (bf16/fp16 by default: 2 bytes)."""
        values = 2 * self.num_layers * self.num_kv_heads * self.head_dim
        return values * bytes_per_value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {field for field in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
