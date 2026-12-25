"""Inspect *how* the model predicts: probabilities, entropy, sentence scores.

A language model does not "know" the next word. At every position it outputs
one score (logit) per vocabulary token; softmax turns those scores into a
probability distribution, and training (cross-entropy) pushes probability
toward the token that actually came next. Everything in this module makes
that distribution visible and measurable:

- ``next_token_distribution`` -- top-k candidates with probabilities, at any
  temperature, plus entropy (how uncertain the model is).
- ``sentence_logprob`` -- total/average log-probability of a sentence; the
  basis of grammar minimal-pair tests and multiple-choice evaluation.
- ``grammar_pair_accuracy`` -- does the model prefer the grammatical sentence?
- ``multiple_choice_accuracy`` -- pick the highest-logprob continuation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TokenCandidate:
    token_id: int
    text: str
    logit: float
    probability: float


def distribution_entropy_bits(probabilities: torch.Tensor) -> float:
    """Entropy in bits: 0 = certain, log2(vocab) = uniform random guessing."""
    probs = probabilities.float()
    probs = probs[probs > 0]
    return float(-(probs * torch.log2(probs)).sum().item())


@torch.no_grad()
def next_token_distribution(
    model,
    tokenizer,
    prompt: str,
    top_k: int = 10,
    temperature: float = 1.0,
    device: str = "cpu",
) -> tuple[list[TokenCandidate], float]:
    """Return (top-k next-token candidates, entropy in bits) for a prompt.

    Temperature divides logits before softmax: below 1 sharpens the
    distribution (more deterministic), above 1 flattens it (more random).
    Temperature 0 is greedy decoding and is handled as argmax by generate().
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0 here; greedy is temperature=0 in generate()")
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("prompt produced no tokens")
    model.eval()
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _, _ = model(idx)
    scaled = logits[0, -1].float() / temperature
    probs = F.softmax(scaled, dim=-1)
    top_probs, top_ids = torch.topk(probs, min(top_k, probs.numel()))
    candidates = [
        TokenCandidate(
            token_id=int(token_id),
            text=tokenizer.decode([int(token_id)]),
            logit=float(logits[0, -1, int(token_id)].item()),
            probability=float(prob.item()),
        )
        for prob, token_id in zip(top_probs, top_ids)
    ]
    return candidates, distribution_entropy_bits(probs)


@torch.no_grad()
def sentence_logprob(
    model, tokenizer, text: str, device: str = "cpu"
) -> tuple[float, float, int]:
    """Return (total logprob, mean logprob per token, scored token count).

    Every token after the first is scored given its left context -- exactly
    the quantity pretraining maximises. Mean logprob (equivalently
    perplexity = exp(-mean)) lets sentences of different lengths compare.
    """
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ValueError("need at least 2 tokens to score a sentence")
    model.eval()
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _, _ = model(idx)
    log_probs = F.log_softmax(logits[0, :-1].float(), dim=-1)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
    token_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    total = float(token_log_probs.sum().item())
    return total, total / len(ids[1:]), len(ids) - 1


def grammar_pair_accuracy(
    model, tokenizer, pairs: list[tuple[str, str]], device: str = "cpu"
) -> tuple[float, list[dict]]:
    """Minimal-pair grammar test (BLiMP-style).

    Each pair is (grammatical, ungrammatical). The model passes a pair when
    it assigns higher mean log-probability to the grammatical sentence.
    Chance is 50%; a model that guesses randomly scores ~50%.
    """
    if not pairs:
        raise ValueError("pairs must not be empty")
    results = []
    correct = 0
    for good, bad in pairs:
        _, good_mean, _ = sentence_logprob(model, tokenizer, good, device)
        _, bad_mean, _ = sentence_logprob(model, tokenizer, bad, device)
        passed = good_mean > bad_mean
        correct += int(passed)
        results.append(
            {"good": good, "bad": bad, "good_mean_logprob": good_mean,
             "bad_mean_logprob": bad_mean, "passed": passed}
        )
    return correct / len(pairs), results


def multiple_choice_accuracy(
    model,
    tokenizer,
    questions: list[dict],
    device: str = "cpu",
) -> tuple[float, list[dict]]:
    """Log-likelihood multiple choice (ARC/HellaSwag-style scoring).

    Each question: {"prompt": str, "choices": [str, ...], "answer": int}.
    The model picks the continuation with the highest mean log-probability
    when appended to the prompt. No generation, no parsing -- just scoring.
    """
    if not questions:
        raise ValueError("questions must not be empty")
    results = []
    correct = 0
    for question in questions:
        scores = []
        for choice in question["choices"]:
            _, mean, _ = sentence_logprob(
                model, tokenizer, question["prompt"] + choice, device
            )
            scores.append(mean)
        picked = max(range(len(scores)), key=lambda i: scores[i])
        passed = picked == int(question["answer"])
        correct += int(passed)
        results.append({"picked": picked, "answer": int(question["answer"]),
                        "scores": scores, "passed": passed})
    return correct / len(questions), results


def perplexity(mean_logprob: float) -> float:
    """Perplexity = exp(-mean logprob). Lower is better; vocab size = random."""
    return math.exp(-mean_logprob)
