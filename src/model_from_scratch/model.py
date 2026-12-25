"""A modern decoder-only Transformer, written to be read.

Architecture (the same family used by Llama / Qwen / SmolLM-class models):

    token embedding (tied with the LM head)
    for each layer:
        x = x + Attention(RMSNorm(x))     # GQA + RoPE + QK-Norm, no biases
        x = x + SwiGLU(RMSNorm(x))        # gated feed-forward, no biases
    logits = LMHead(RMSNorm(x))

Nothing here is loaded from another model. Weights start random; whatever the
model knows afterwards came from the data you trained it on. That is what
"from scratch" means in this repository.

Generation uses a KV cache: keys/values for past tokens are computed once and
reused, so each new token costs one position of work instead of the whole
sequence. ``tests/test_model.py`` proves cached and uncached logits agree.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import ModelConfig

# One (key, value) pair per layer; each tensor is
# (batch, num_kv_heads, seq_len, head_dim).
KVCache = list[tuple[torch.Tensor, torch.Tensor]]


class RMSNorm(nn.Module):
    """Root-mean-square normalisation, computed in float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x1, x2) -> (-x2, x1) across the two halves of head_dim."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary embeddings. ``x``: (batch, heads, seq, head_dim)."""
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    """Grouped-Query Attention with QK-Norm and RoPE. No biases anywhere."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_size
        kv_dim = config.num_kv_heads * config.head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else nn.Identity()
        self.dropout_p = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, seq, _ = x.shape
        cfg = self.config

        q = self.q_proj(x).view(batch, seq, cfg.num_heads, cfg.head_dim)
        k = self.k_proj(x).view(batch, seq, cfg.num_kv_heads, cfg.head_dim)
        v = self.v_proj(x).view(batch, seq, cfg.num_kv_heads, cfg.head_dim)

        # QK-Norm runs per head, before RoPE (order used by modern recipes).
        q = self.q_norm(q).transpose(1, 2)  # (batch, heads, seq, head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None:
            past_k, past_v = cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        new_cache = (k, v)

        # Expand KV heads to query heads. (SDPA also has enable_gqa on newer
        # PyTorch; explicit repeat_interleave works everywhere and is clearer.)
        if cfg.kv_groups > 1:
            k_full = k.repeat_interleave(cfg.kv_groups, dim=1)
            v_full = v.repeat_interleave(cfg.kv_groups, dim=1)
        else:
            k_full, v_full = k, v

        # Causal masking: during training/prefill every position may only see
        # itself and earlier positions. During single-token decode with a
        # cache, the one query may see the whole cache, so no mask is needed.
        is_causal = seq > 1
        attn = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch, seq, cfg.hidden_size)
        return self.o_proj(attn), new_cache


class SwiGLU(nn.Module):
    """Gated feed-forward: down(silu(gate(x)) * up(x)). No biases."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d, hidden = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    """Mixture-of-Experts feed-forward with top-k routing.

    Each token is sent to only ``experts_per_token`` of ``num_experts``
    SwiGLU experts, so total parameters grow faster than compute per token.
    A Switch-style auxiliary loss (coefficient applied by the model) keeps
    tokens spread across experts instead of collapsing onto one.

    This readable implementation loops over experts; production systems use
    grouped GEMMs and expert parallelism. Same maths, honest speed note.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(config) for _ in range(config.num_experts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, d = x.shape
        flat = x.view(-1, d)
        router_logits = self.router(flat)  # (tokens, experts)
        router_probs = F.softmax(router_logits.float(), dim=-1)
        top_probs, top_idx = torch.topk(
            router_probs, self.config.experts_per_token, dim=-1
        )
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            # Tokens that picked this expert, and at which top-k slot.
            token_rows, slots = torch.where(top_idx == expert_id)
            if token_rows.numel() == 0:
                continue
            weights = top_probs[token_rows, slots].to(flat.dtype).unsqueeze(-1)
            out.index_add_(0, token_rows, expert(flat[token_rows]) * weights)

        # Switch load-balancing loss: E * sum(f_i * P_i), where f_i is the
        # fraction of routing decisions sent to expert i and P_i the mean
        # router probability. Minimised when routing is uniform.
        one_hot = F.one_hot(top_idx, num_classes=self.config.num_experts).float()
        fraction = one_hot.mean(dim=(0, 1))
        mean_prob = router_probs.mean(dim=0)
        aux_loss = self.config.num_experts * torch.sum(fraction * mean_prob)
        return out.view(batch, seq, d), aux_loss


class Block(nn.Module):
    """Pre-norm residual block: norm first, then the sub-layer, then add."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.attention = Attention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = MoE(config) if config.num_experts > 1 else SwiGLU(config)
        self.last_aux_loss: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attention(self.attn_norm(x), cos, sin, cache)
        x = x + attn_out
        if isinstance(self.mlp, MoE):
            mlp_out, self.last_aux_loss = self.mlp(self.mlp_norm(x))
        else:
            mlp_out = self.mlp(self.mlp_norm(x))
            self.last_aux_loss = None
        x = x + mlp_out
        return x, new_cache


class LanguageModel(nn.Module):
    """Decoder-only language model with tied embeddings and a KV cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_embeddings:
            # One matrix reads tokens in and scores tokens out. At small scale
            # this saves a large fraction of all parameters.
            self.lm_head.weight = self.embed.weight

        # RoPE tables are buffers, not parameters: they are never trained.
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim)
        )
        positions = torch.arange(config.max_seq_len).float() / config.rope_scaling_factor
        angles = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim/2)
        emb = torch.cat((angles, angles), dim=-1)  # match _rotate_half layout
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

        self.gradient_checkpointing = False
        self.apply(self._init_weights)
        # Residual output projections get a smaller init so the residual
        # stream does not grow with depth (GPT-2 / Llama-style scaling).
        residual_std = 0.02 / math.sqrt(2 * config.num_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=residual_std)
            if isinstance(layer.mlp, MoE):
                for expert in layer.mlp.experts:
                    nn.init.normal_(expert.down_proj.weight, mean=0.0, std=residual_std)
            else:
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[KVCache]]:
        """Run the model.

        Args:
            idx: Token IDs, shape (batch, seq). With a cache, this is only the
                new tokens since the cached prefix.
            targets: Optional next-token IDs, same shape as ``idx``. Use -100
                for positions that must not contribute to the loss (padding,
                prompt tokens during SFT).
            past_key_values: KV cache from a previous call.
            use_cache: Return the updated KV cache.

        Returns:
            (logits, loss_or_None, cache_or_None). Logits shape is
            (batch, seq, vocab_size).
        """
        if idx.dim() != 2:
            raise ValueError(f"idx must be (batch, seq), got shape {tuple(idx.shape)}")
        _, seq = idx.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        if past_len + seq > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq} exceeds max_seq_len "
                f"{self.config.max_seq_len}. Crop the context or build a model "
                "with a larger max_seq_len; positions beyond it do not exist."
            )

        cos = self.rope_cos[past_len : past_len + seq].view(1, 1, seq, -1)
        sin = self.rope_sin[past_len : past_len + seq].view(1, 1, seq, -1)

        x = self.embed(idx)
        new_cache: KVCache = []
        for i, layer in enumerate(self.layers):
            layer_cache = past_key_values[i] if past_key_values else None
            if self.gradient_checkpointing and self.training and not use_cache:
                # Recompute activations in the backward pass to save memory.
                # Only valid without a cache, which is the training case.
                def run_block(hidden, cos=cos, sin=sin, layer=layer):
                    out, _ = layer(hidden, cos, sin, None)
                    return out

                x = grad_checkpoint(run_block, x, use_reentrant=False)
                new_cache.append(layer_cache)  # type: ignore[arg-type]
            else:
                x, layer_new_cache = layer(x, cos, sin, layer_cache)
                new_cache.append(layer_new_cache)

        logits = self.lm_head(self.final_norm(x))

        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match idx "
                    f"shape {tuple(idx.shape)}"
                )
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
            aux_losses = [
                layer.last_aux_loss
                for layer in self.layers
                if layer.last_aux_loss is not None
            ]
            if aux_losses:
                # MoE load-balancing term (Switch Transformer style).
                loss = loss + 0.01 * torch.stack(aux_losses).mean()
        return logits, loss, (new_cache if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.7,
        top_k: Optional[int] = None,
        top_p: Optional[float] = 0.9,
        min_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> tuple[torch.Tensor, str]:
        """Generate with a KV cache. Returns (full_ids, finish_reason).

        finish_reason is ``"stop"`` when EOS was produced and ``"length"``
        when the token budget ran out. A ``"length"`` reply is truncated even
        if it looks complete -- always surface this to the user.
        """
        if idx.dim() != 2 or idx.shape[0] != 1:
            raise ValueError("generate() expects a single sequence: shape (1, seq)")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if temperature < 0:
            raise ValueError("temperature must be >= 0 (0 means greedy)")

        self.eval()
        # Never exceed the position budget: keep the most recent tokens.
        room = self.config.max_seq_len - max_new_tokens
        if room <= 0:
            raise ValueError(
                "max_new_tokens leaves no room for a prompt inside max_seq_len"
            )
        if idx.shape[1] > room:
            idx = idx[:, -room:]

        logits, _, cache = self(idx, use_cache=True)
        finish_reason = "length"
        for _ in range(max_new_tokens):
            next_logits = logits[0, -1].float()
            if repetition_penalty != 1.0:
                seen = torch.unique(idx[0])
                penalised = next_logits[seen]
                next_logits[seen] = torch.where(
                    penalised > 0,
                    penalised / repetition_penalty,
                    penalised * repetition_penalty,
                )
            if temperature == 0:
                next_token = torch.argmax(next_logits, keepdim=True)
            else:
                probs = _sample_probs(next_logits / temperature, top_k, top_p, min_p)
                next_token = torch.multinomial(probs, num_samples=1)
            next_token = next_token.view(1, 1)
            idx = torch.cat((idx, next_token), dim=1)
            if eos_token_id is not None and int(next_token.item()) == eos_token_id:
                finish_reason = "stop"
                break
            if idx.shape[1] >= self.config.max_seq_len:
                break
            logits, _, cache = self(next_token, past_key_values=cache, use_cache=True)
        return idx, finish_reason


def _sample_probs(
    logits: torch.Tensor,
    top_k: Optional[int],
    top_p: Optional[float],
    min_p: Optional[float] = None,
) -> torch.Tensor:
    """Apply top-k, nucleus (top-p) and min-p filtering; return probabilities.

    min-p keeps tokens whose probability is at least ``min_p`` times the
    top token's probability, so the cutoff adapts to model confidence.
    """
    if top_k is not None and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that crosses the threshold, drop the rest.
        remove = cumulative - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probs = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
        probs = probs / probs.sum()
    if min_p is not None and 0.0 < min_p < 1.0:
        probs = probs.masked_fill(probs < min_p * probs.max(), 0.0)
        probs = probs / probs.sum()
    return probs
