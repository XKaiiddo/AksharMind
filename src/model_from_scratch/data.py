"""Data pipeline: documents -> token binaries -> training batches.

Rules this module enforces (each one prevents a classic silent failure):

1. Split train/validation by *document* before tokenising into a stream.
   Splitting a token stream leaks near-duplicate context into validation and
   makes your loss look better than it is.
2. Join documents with an EOS token and pack them; do not pad pretraining
   sequences. Padding wastes compute and teaches the model pad-token noise.
3. Store token IDs as uint16 when vocab <= 65535 (half the disk/RAM of int32).
4. Read with ``numpy.memmap`` so a multi-GB corpus never needs to fit in RAM.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch


def split_documents(
    documents: Sequence[str], val_fraction: float = 0.005, seed: int = 1337
) -> tuple[list[str], list[str]]:
    """Deterministic document-level train/val split."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(documents) < 2:
        raise ValueError("Need at least 2 documents to make a train/val split")
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    val_count = max(1, int(round(len(documents) * val_fraction)))
    val_idx = set(order[:val_count])
    train = [doc for i, doc in enumerate(documents) if i not in val_idx]
    val = [doc for i, doc in enumerate(documents) if i in val_idx]
    return train, val


def _dtype_for_vocab(vocab_size: int) -> np.dtype:
    return np.dtype(np.uint16) if vocab_size <= 65535 else np.dtype(np.uint32)


def write_token_bin(
    documents: Iterable[str],
    tokenizer,
    out_path: str | Path,
    add_bos: bool = False,
) -> int:
    """Tokenise documents into a flat binary file. Returns token count.

    Every document ends with EOS so the model learns where documents stop.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = _dtype_for_vocab(tokenizer.vocab_size)
    total = 0
    with open(out_path, "wb") as handle:
        for doc in documents:
            ids = tokenizer.encode(doc)
            if add_bos:
                ids = [tokenizer.bos_id, *ids]
            ids.append(tokenizer.eos_id)
            array = np.asarray(ids, dtype=dtype)
            if array.size and int(array.max()) >= tokenizer.vocab_size:
                raise ValueError("Tokenizer produced an ID outside its vocabulary")
            array.tofile(handle)
            total += int(array.size)
    return total


def prepare_corpus(
    documents: Sequence[str],
    tokenizer,
    out_dir: str | Path,
    val_fraction: float = 0.005,
    seed: int = 1337,
    sources: Optional[Sequence[dict]] = None,
) -> dict:
    """Split, tokenise and write ``train.bin`` / ``val.bin`` + metadata.

    ``sources`` is where you record provenance: dataset name, URL, licence and
    share for everything in the corpus. Future-you (and anyone auditing your
    model) will thank present-you. See ``docs/03-data.md``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_docs, val_docs = split_documents(documents, val_fraction, seed)
    train_tokens = write_token_bin(train_docs, tokenizer, out_dir / "train.bin")
    val_tokens = write_token_bin(val_docs, tokenizer, out_dir / "val.bin")
    metadata = {
        "vocab_size": tokenizer.vocab_size,
        "dtype": str(_dtype_for_vocab(tokenizer.vocab_size)),
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "seed": seed,
        "sources": list(sources or []),
        "train_sha256": _sha256(out_dir / "train.bin"),
        "val_sha256": _sha256(out_dir / "val.bin"),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TokenDataset:
    """Random windows from a flat token binary (the nanoGPT-style loader)."""

    def __init__(self, path: str | Path, vocab_size: int) -> None:
        self.path = Path(path)
        self.dtype = _dtype_for_vocab(vocab_size)
        self.data = np.memmap(self.path, dtype=self.dtype, mode="r")
        if len(self.data) < 2:
            raise ValueError(f"{path} holds fewer than 2 tokens")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self,
        batch_size: int,
        seq_len: int,
        device: str | torch.device = "cpu",
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, y) where y is x shifted by one token (next-token task)."""
        max_start = len(self.data) - seq_len - 1
        if max_start <= 0:
            raise ValueError(
                f"Corpus has {len(self.data)} tokens; need more than "
                f"seq_len+1 = {seq_len + 1} to draw a window"
            )
        starts = torch.randint(
            0, max_start, (batch_size,), generator=generator
        ).tolist()
        x = torch.stack(
            [torch.from_numpy(np.asarray(self.data[s : s + seq_len], dtype=np.int64)) for s in starts]
        )
        y = torch.stack(
            [
                torch.from_numpy(
                    np.asarray(self.data[s + 1 : s + 1 + seq_len], dtype=np.int64)
                )
                for s in starts
            ]
        )
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
