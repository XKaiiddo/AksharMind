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
from .planning import SIZE_LADDER, dataset_plan, ladder_table, plan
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

__version__ = "0.4.0"

__all__ = [
    "SIZE_LADDER",
    "LoRALinear",
    "SPECIAL_TOKENS",
    "analogy",
    "apply_lora",
    "calculator",
    "dataset_plan",
    "ladder_table",
    "plan",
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

from .action_tokens import ActionTokenizer, action_only_loss, action_token_accuracy
from .attention_variants import MLACompression, alibi_bias, alibi_slopes, sliding_window_mask
from .data_mixture import (
    drop_noop_actions,
    effective_dataset_size,
    expected_repeats,
    filter_failed_demonstrations,
    mixture_probabilities,
)
from .distributed import (
    ddp_allreduce_bytes,
    gradient_accumulation_steps,
    pipeline_bubble_fraction,
    zero_memory_per_gpu,
)
from .finetune_strategies import apply_strategy, lora_parameter_count, trainable_report
from .inference import (
    ContinuousBatcher,
    expected_speculative_tokens,
    kv_cache_bytes,
    speculative_speedup,
    verify_draft_token,
)
from .metrics import bootstrap_ci, expected_calibration_error, format_success, pass_at_k, success_rate
from .optimizers import Muon, newton_schulz_orthogonalize, split_muon_adamw
from .quantization import (
    dequantize_groupwise,
    model_memory_bytes,
    quantization_error,
    quantize_groupwise,
    training_memory_bytes,
)
from .rl import grpo_advantages, ipo_loss, kto_loss, ppo_clipped_objective
from .sampling import entropy_bits, min_p_filter, repetition_penalty, sample_next, top_k_filter, top_p_filter
from .scaling import chinchilla_loss, compute_optimal, doubling_gain, model_flops_utilization
from .stability import LossSpikeDetector, clip_grad_norm_, logit_softcap, wsd_learning_rate, z_loss
from .vision import DualEncoderFusion, PatchEmbed, VisionProjector, num_image_tokens, splice_image_tokens

__all__ += [
    "ActionTokenizer", "action_only_loss", "action_token_accuracy",
    "MLACompression", "alibi_bias", "alibi_slopes", "sliding_window_mask",
    "drop_noop_actions", "effective_dataset_size", "expected_repeats",
    "filter_failed_demonstrations", "mixture_probabilities",
    "ddp_allreduce_bytes", "gradient_accumulation_steps",
    "pipeline_bubble_fraction", "zero_memory_per_gpu",
    "apply_strategy", "lora_parameter_count", "trainable_report",
    "ContinuousBatcher", "expected_speculative_tokens", "kv_cache_bytes",
    "speculative_speedup", "verify_draft_token",
    "bootstrap_ci", "expected_calibration_error", "format_success",
    "pass_at_k", "success_rate",
    "Muon", "newton_schulz_orthogonalize", "split_muon_adamw",
    "dequantize_groupwise", "model_memory_bytes", "quantization_error",
    "quantize_groupwise", "training_memory_bytes",
    "grpo_advantages", "ipo_loss", "kto_loss", "ppo_clipped_objective",
    "entropy_bits", "min_p_filter", "repetition_penalty", "sample_next",
    "top_k_filter", "top_p_filter",
    "chinchilla_loss", "compute_optimal", "doubling_gain",
    "model_flops_utilization",
    "LossSpikeDetector", "clip_grad_norm_", "logit_softcap",
    "wsd_learning_rate", "z_loss",
    "DualEncoderFusion", "PatchEmbed", "VisionProjector",
    "num_image_tokens", "splice_image_tokens",
]
