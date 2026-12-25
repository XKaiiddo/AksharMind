"""Tokenizers: one zero-dependency byte tokenizer, one trainable BPE.

Which one should you use?

* ``ByteTokenizer`` -- every UTF-8 byte is a token. Vocab is tiny (256 +
  specials), nothing is ever out-of-vocabulary, and it needs no training.
  Sequences are long, so it is for learning, smoke tests and tiny models.
* ``BPETokenizer`` -- byte-level BPE trained on *your* corpus with the
  Hugging Face ``tokenizers`` library. This is the recommended route for a
  real model: common words become single tokens, sequences get ~4x shorter
  than bytes for English, and the vocabulary is yours.

Using someone else's pretrained tokenizer (GPT-2, Llama, ...) is fine for a
baseline experiment, but then the vocabulary is not yours -- say so honestly
if you publish. See ``docs/02-tokenizer.md`` for the full comparison.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Iterable, Optional, Sequence

# Special tokens must exist BEFORE pretraining and must appear in training
# data (at least in the final annealing / SFT phase). A stop token the model
# has never seen in context will not reliably stop generation.
SPECIAL_TOKENS: list[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


class ByteTokenizer:
    """UTF-8 bytes as tokens. IDs 0..255 are bytes, specials follow."""

    def __init__(self, special_tokens: Sequence[str] = SPECIAL_TOKENS) -> None:
        self.special_tokens = list(special_tokens)
        self._special_to_id = {
            token: 256 + i for i, token in enumerate(self.special_tokens)
        }
        self._id_to_special = {v: k for k, v in self._special_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.special_tokens)

    def token_id(self, token: str) -> int:
        if token not in self._special_to_id:
            raise KeyError(f"Unknown special token: {token!r}")
        return self._special_to_id[token]

    @property
    def pad_id(self) -> int:
        return self.token_id("<|pad|>")

    @property
    def bos_id(self) -> int:
        return self.token_id("<|bos|>")

    @property
    def eos_id(self) -> int:
        return self.token_id("<|eos|>")

    def encode(self, text: str) -> list[int]:
        """Encode plain text. Special-token strings are NOT parsed here --
        use :meth:`encode_with_specials` for chat templates, so user text can
        never accidentally inject a control token."""
        return list(unicodedata.normalize("NFC", text).encode("utf-8"))

    def encode_with_specials(self, text: str) -> list[int]:
        """Encode text that may contain literal special tokens (templates)."""
        ids: list[int] = []
        rest = text
        while rest:
            match: Optional[str] = None
            match_at = len(rest)
            for token in self.special_tokens:
                at = rest.find(token)
                if at != -1 and at < match_at:
                    match, match_at = token, at
            if match is None:
                ids.extend(self.encode(rest))
                break
            ids.extend(self.encode(rest[:match_at]))
            ids.append(self._special_to_id[match])
            rest = rest[match_at + len(match) :]
        return ids

    def decode(self, ids: Iterable[int], skip_specials: bool = True) -> str:
        raw = bytearray()
        pieces: list[str] = []
        for token_id in ids:
            if token_id < 256:
                raw.append(token_id)
            else:
                if raw:
                    pieces.append(bytes(raw).decode("utf-8", errors="replace"))
                    raw.clear()
                if not skip_specials:
                    pieces.append(self._id_to_special.get(token_id, ""))
        if raw:
            pieces.append(bytes(raw).decode("utf-8", errors="replace"))
        return "".join(pieces)


class BPETokenizer:
    """Byte-level BPE trained on your own corpus (recommended for real runs).

    Requires the optional ``tokenizers`` package:
    ``pip install "aksharmind[tokenizer]"``.
    """

    def __init__(self, backend) -> None:  # tokenizers.Tokenizer
        self._tok = backend

    # -- construction -----------------------------------------------------
    @classmethod
    def train(
        cls,
        files: Sequence[str | Path],
        vocab_size: int = 32768,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        """Train BPE on plain-text files (one document per line is fine).

        The training corpus should look like the pretraining corpus: same
        languages, same mix of prose/code/maths. A tokenizer trained only on
        English will waste tokens on Hindi, and vice versa.
        """
        try:
            from tokenizers import Tokenizer, decoders, models, normalizers
            from tokenizers import pre_tokenizers, processors, trainers
        except ImportError as exc:  # pragma: no cover - exercised by users
            raise ImportError(
                "BPETokenizer needs tokenizers>=0.15,<1.0: pip install \"tokenizers>=0.15,<1.0\""
            ) from exc

        if vocab_size <= 256 + len(special_tokens):
            raise ValueError(
                f"vocab_size={vocab_size} is too small: byte-level BPE needs "
                f"room for 256 bytes + {len(special_tokens)} specials + merges"
            )
        tokenizer = Tokenizer(models.BPE())
        # NFC only: compose accents, but never lowercase or strip them --
        # case and accents carry meaning the model should be able to use.
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(special_tokens),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tokenizer.train([str(f) for f in files], trainer)
        return cls(tokenizer)

    @classmethod
    def from_file(cls, path: str | Path) -> "BPETokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))

    # -- use --------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def token_id(self, token: str) -> int:
        token_id = self._tok.token_to_id(token)
        if token_id is None:
            raise KeyError(f"Token not in vocabulary: {token!r}")
        return token_id

    @property
    def pad_id(self) -> int:
        return self.token_id("<|pad|>")

    @property
    def bos_id(self) -> int:
        return self.token_id("<|bos|>")

    @property
    def eos_id(self) -> int:
        return self.token_id("<|eos|>")

    def encode(self, text: str) -> list[int]:
        """Encode plain text; special-token strings stay literal text."""
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_with_specials(self, text: str) -> list[int]:
        """Encode template text, parsing literal special tokens."""
        # The tokenizers library parses added/special tokens in the input
        # when encoding, which is exactly what a chat template needs. User
        # content must go through encode() instead, never this method.
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Iterable[int], skip_specials: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_specials)


def fertility(tokenizer, texts: Sequence[str]) -> float:
    """Average characters per token. Higher = more efficient tokenizer.

    Rough healthy ranges: English ~4, Roman Hinglish ~3.5, Devanagari ~2-3.
    If your main language is far below these, your tokenizer was trained on
    the wrong mix.
    """
    chars = sum(len(t) for t in texts)
    tokens = sum(len(tokenizer.encode(t)) for t in texts)
    if tokens == 0:
        raise ValueError("No tokens produced; check the input texts")
    return chars / tokens
