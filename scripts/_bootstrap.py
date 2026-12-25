"""Let scripts run from a fresh clone without installing the package first."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def load_tokenizer(spec: str):
    """``byte`` for the byte tokenizer, otherwise a BPE tokenizer.json path."""
    from model_from_scratch import BPETokenizer, ByteTokenizer

    if spec == "byte":
        return ByteTokenizer()
    return BPETokenizer.from_file(spec)
