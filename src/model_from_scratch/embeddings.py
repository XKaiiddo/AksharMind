"""Related words from embedding geometry.

Tokens used in similar contexts end up with similar embedding vectors
(the distributional hypothesis). Cosine similarity finds related tokens;
vector arithmetic (king - man + woman ~ queen) probes relationships.
Both are *measurements on your trained model*, not magic: an untrained or
undertrained model returns noise, and that noise is itself a useful signal.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _normalised(model) -> torch.Tensor:
    weight = model.embed.weight.detach().float()
    return F.normalize(weight, dim=-1)


def nearest_tokens(model, tokenizer, text: str, top_k: int = 10) -> list[tuple[str, float]]:
    """Tokens whose embeddings point most similarly to ``text``'s first token.

    With a BPE tokenizer a word may be several tokens; this uses the first
    token and says so in the CLI. Byte tokenizers give byte neighbours,
    which teach the same geometry at character level.
    """
    ids = tokenizer.encode(text)
    if not ids:
        raise ValueError("text produced no tokens")
    table = _normalised(model)
    query = table[ids[0]]
    sims = table @ query
    sims[ids[0]] = -float("inf")  # exclude itself
    top = torch.topk(sims, min(top_k, sims.numel()))
    return [
        (tokenizer.decode([int(i)]), float(s.item()))
        for s, i in zip(top.values, top.indices)
    ]


def analogy(
    model, tokenizer, a: str, b: str, c: str, top_k: int = 5
) -> list[tuple[str, float]]:
    """Solve a : b :: c : ? via vec(b) - vec(a) + vec(c), nearest neighbour.

    The three input tokens are excluded from results; without that step the
    search usually just returns c.
    """
    def first_id(text: str) -> int:
        ids = tokenizer.encode(text)
        if not ids:
            raise ValueError(f"{text!r} produced no tokens")
        return ids[0]

    table = _normalised(model)
    ia, ib, ic = first_id(a), first_id(b), first_id(c)
    target = F.normalize(table[ib] - table[ia] + table[ic], dim=-1)
    sims = table @ target
    for i in (ia, ib, ic):
        sims[i] = -float("inf")
    top = torch.topk(sims, min(top_k, sims.numel()))
    return [
        (tokenizer.decode([int(i)]), float(s.item()))
        for s, i in zip(top.values, top.indices)
    ]


def cosine_similarity(model, tokenizer, left: str, right: str) -> float:
    """Cosine similarity between two tokens' embeddings, in [-1, 1]."""
    table = _normalised(model)
    a = tokenizer.encode(left)
    b = tokenizer.encode(right)
    if not a or not b:
        raise ValueError("both inputs must produce tokens")
    return float((table[a[0]] @ table[b[0]]).item())
