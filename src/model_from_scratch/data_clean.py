"""Data cleaning: dedupe and quality filters before tokenisation.

Duplicated documents are memorised, not learned from, and they silently
waste your token budget. This module provides exact dedupe (normalised
hash) and near-dedupe (word-shingle Jaccard), plus simple quality filters.
Production pipelines use MinHash/LSH at scale; the principle is identical.
"""

from __future__ import annotations

import hashlib
import re

_WHITESPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip().lower())


def exact_dedupe(documents: list[str]) -> tuple[list[str], int]:
    """Drop documents whose normalised text repeats. Returns (kept, dropped)."""
    seen: set[str] = set()
    kept: list[str] = []
    for doc in documents:
        digest = hashlib.sha256(normalise(doc).encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(doc)
    return kept, len(documents) - len(kept)


def _shingles(text: str, size: int = 5) -> set[tuple[str, ...]]:
    words = normalise(text).split()
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def near_dedupe(
    documents: list[str], threshold: float = 0.8
) -> tuple[list[str], int]:
    """Drop documents whose word-shingle Jaccard similarity exceeds threshold.

    O(n^2) -- correct for teaching and small corpora. For billions of tokens
    use MinHash LSH banding (same shingles, approximate buckets).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    kept: list[str] = []
    kept_shingles: list[set[tuple[str, ...]]] = []
    dropped = 0
    for doc in documents:
        shingles = _shingles(doc)
        duplicate = False
        for existing in kept_shingles:
            union = len(shingles | existing)
            similarity = len(shingles & existing) / union if union else 1.0
            if similarity >= threshold:
                duplicate = True
                break
        if duplicate:
            dropped += 1
        else:
            kept.append(doc)
            kept_shingles.append(shingles)
    return kept, dropped


def quality_filter(
    documents: list[str],
    min_chars: int = 50,
    max_symbol_ratio: float = 0.3,
) -> tuple[list[str], int]:
    """Drop too-short or symbol-heavy documents (boilerplate, menus, spam)."""
    kept = []
    for doc in documents:
        text = doc.strip()
        if len(text) < min_chars:
            continue
        symbols = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
        if symbols / max(len(text), 1) > max_symbol_ratio:
            continue
        kept.append(doc)
    return kept, len(documents) - len(kept)
