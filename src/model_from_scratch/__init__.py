"""AksharMind -- Build Your Own Model From Scratch.

A readable, tested, modern decoder-only Transformer plus the full pipeline
around it: tokenizer -> data -> pretraining -> SFT -> evaluation -> generation.
Weights always start random. No pretrained checkpoint is loaded anywhere.
"""

from .analysis import (
    grammar_pair_accuracy,
    multiple_choice_accuracy,
    next_token_distribution,
    perplexity,
    sentence_logprob,
)
from .chat import build_sft_example, collate_sft, render_chat
from .compute import chinchilla_tokens, estimate_cost, estimate_hours, training_flops
from .data_clean import exact_dedupe, near_dedupe, quality_filter
from .embeddings import analogy, cosine_similarity, nearest_tokens
from .lora import LoRALinear, apply_lora, trainable_parameter_count
from .preference import dpo_loss, sequence_logprob
from .tools import calculator, execute_tool_call, parse_tool_call
from .config import ModelConfig
from .data import TokenDataset, prepare_corpus, split_documents
from .model import LanguageModel
from .tokenizer import SPECIAL_TOKENS, BPETokenizer, ByteTokenizer, fertility
from .train_utils import (
    build_optimizer,
    learning_rate_at,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)

__version__ = "0.2.0"

__all__ = [
    "LoRALinear",
    "SPECIAL_TOKENS",
    "analogy",
    "apply_lora",
    "calculator",
    "chinchilla_tokens",
    "cosine_similarity",
    "dpo_loss",
    "estimate_cost",
    "estimate_hours",
    "exact_dedupe",
    "execute_tool_call",
    "grammar_pair_accuracy",
    "multiple_choice_accuracy",
    "near_dedupe",
    "nearest_tokens",
    "next_token_distribution",
    "parse_tool_call",
    "perplexity",
    "quality_filter",
    "sentence_logprob",
    "sequence_logprob",
    "trainable_parameter_count",
    "training_flops",
    "BPETokenizer",
    "ByteTokenizer",
    "LanguageModel",
    "ModelConfig",
    "TokenDataset",
    "build_optimizer",
    "build_sft_example",
    "collate_sft",
    "fertility",
    "learning_rate_at",
    "load_checkpoint",
    "prepare_corpus",
    "render_chat",
    "save_checkpoint",
    "set_seed",
    "split_documents",
]
