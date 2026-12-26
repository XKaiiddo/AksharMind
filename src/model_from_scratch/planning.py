"""Model planning calculator: dataset, compute, memory, cost, prediction.

Every number here comes from a stated formula with stated assumptions --
nothing is guessed silently. Sources for the formulas (full credits in
CREDITS.md):

- Training FLOPs ``C ~= 6 * N * D`` and the loss surface
  ``L(N, D) = E + A/N^alpha + B/D^beta``: Hoffmann et al. (2022),
  "Training Compute-Optimal Large Language Models" (Chinchilla),
  arXiv:2203.15556. ``N`` there is *non-embedding* parameters.
- ~20 tokens/parameter compute-optimal rule: same paper.
- AdamW state memory (two fp32 moments per parameter): Loshchilov &
  Hutter (2019), arXiv:1711.05101; mixed-precision layout follows
  Micikevicius et al. (2018), arXiv:1710.02237.
- ZeRO sharding stages: Rajbhandari et al. (2020), arXiv:1910.02054.
- GPU peak FLOPs / memory / bandwidth: NVIDIA vendor spec sheets
  (T4, A100 SXM, H100 SXM). Peaks are brochure numbers; real training
  reaches a fraction (MFU), which is an explicit parameter here.

Estimates are labelled estimates. Loss/perplexity predictions are the
Chinchilla fit's output, not a promise about your dataset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import ModelConfig
from .scaling import chinchilla_loss

# ---------------------------------------------------------------- GPUs
# peak_bf16_tflops: dense bf16/fp16 tensor peak from NVIDIA spec sheets.
# bandwidth_gbs: HBM bandwidth. memory_gb: HBM capacity.
GPUS = {
    "T4": {"peak_tflops": 65.0, "memory_gb": 16, "bandwidth_gbs": 320.0,
           "example_price_usd_hour": 0.35},
    "A100": {"peak_tflops": 312.0, "memory_gb": 80, "bandwidth_gbs": 1935.0,
             "example_price_usd_hour": 1.50},
    "H100": {"peak_tflops": 989.0, "memory_gb": 80, "bandwidth_gbs": 3350.0,
             "example_price_usd_hour": 3.00},
}
# Prices above are ILLUSTRATIVE cloud examples only -- always check your
# provider's current price. They exist so the cost formula has an input.

DEFAULT_MFU = 0.35  # typical well-tuned training MFU assumption (labelled)


# ---------------------------------------------------------------- sizes
@dataclass(frozen=True)
class SizePreset:
    name: str
    config: ModelConfig
    capability: str       # honest qualitative prediction
    best_for: str


def _cfg(vocab, d, layers, heads, kv, inter, ctx, tie=True):
    return ModelConfig(vocab_size=vocab, hidden_size=d, num_layers=layers,
                       num_heads=heads, num_kv_heads=kv,
                       intermediate_size=inter, max_seq_len=ctx,
                       tie_embeddings=tie, qk_norm=True)


SIZE_LADDER = [
    SizePreset("50M", _cfg(32768, 512, 12, 8, 2, 1408, 2048),
               "Learns grammar and short-range patterns; answers are "
               "mostly memorised fragments. Not a chatbot.",
               "Learning the full pipeline end-to-end"),
    SizePreset("100M", _cfg(32768, 576, 24, 9, 3, 1408, 2048),
               "Fluent short sentences, basic facts if data is clean; "
               "reasoning is unreliable. AksharMind flagship.",
               "Serious from-scratch training on free/cheap GPU"),
    SizePreset("250M", _cfg(32768, 1024, 18, 16, 4, 2816, 2048),
               "Coherent paragraphs, simple Q&A after SFT; still weak "
               "at multi-step reasoning and code.",
               "Small domain assistant (one language/topic)"),
    SizePreset("500M", _cfg(49152, 1024, 36, 16, 4, 3072, 2048),
               "Decent chat after SFT, basic code completion, noticeable "
               "world knowledge. Hallucinates confidently.",
               "Usable small chatbot / edge deployment"),
    SizePreset("1B", _cfg(49152, 1536, 36, 24, 6, 4096, 4096),
               "Good chat, summarisation and simple reasoning; the "
               "smallest size that feels like a real assistant.",
               "Phone/laptop inference, real product experiments"),
    SizePreset("3B", _cfg(65536, 2560, 36, 32, 8, 6912, 4096, tie=False),
               "Strong chat and code help, multi-step reasoning starts "
               "working; still below frontier models on hard tasks.",
               "Production small model, single-GPU serving"),
    SizePreset("7B", _cfg(65536, 4096, 30, 32, 8, 14336, 8192, tie=False),
               "The classic open-model class: strong general chat, "
               "code, and reasoning with good data + SFT/DPO.",
               "General assistant; needs a real training budget"),
    SizePreset("10B", _cfg(65536, 4096, 44, 32, 8, 14336, 8192, tie=False),
               "Better knowledge/reasoning than 7B at ~40% more cost; "
               "gains shrink without better data.",
               "When 7B quality is not enough and budget allows"),
]


def non_embedding_parameters(config: ModelConfig) -> int:
    """N as Chinchilla defines it: total minus embedding table(s)."""
    emb = config.vocab_size * config.hidden_size
    return config.parameter_count() - emb * (1 if config.tie_embeddings else 2)


# ---------------------------------------------------------------- tokens
def dataset_plan(parameters: int, tokens_per_parameter: float = 20.0) -> dict:
    """How much data for a model of this size.

    tokens = tokens_per_parameter * N. 20 = Chinchilla compute-optimal.
    Deployed small models are usually OVERTRAINED (100-2000 tok/param)
    because training is paid once and inference forever.
    Text size assumes ~4 bytes/token (English BPE average, labelled
    assumption); token-id storage assumes uint32 (4 bytes) or uint16
    (2 bytes, only if vocab < 65536).
    """
    if parameters <= 0 or tokens_per_parameter <= 0:
        raise ValueError("parameters and tokens_per_parameter must be > 0")
    tokens = parameters * tokens_per_parameter
    return {
        "tokens": tokens,
        "tokens_per_parameter": tokens_per_parameter,
        "text_gb_at_4_bytes_per_token": tokens * 4 / 1e9,
        "token_ids_gb_uint32": tokens * 4 / 1e9,
        "token_ids_gb_uint16": tokens * 2 / 1e9,
        "rating": rate_tokens_per_parameter(tokens_per_parameter),
    }


def rate_tokens_per_parameter(tpp: float) -> str:
    """Rating criteria (stated, not vibes):
    <5 severely undertrained; 5-15 undertrained; 15-30 compute-optimal
    zone; 30-200 overtrained on purpose (good for small deployed
    models); >200 diminishing returns unless data is excellent.
    """
    if tpp < 5:
        return "Bad (severely undertrained)"
    if tpp < 15:
        return "Good (undertrained, loss left on the table)"
    if tpp <= 30:
        return "Recommended (Chinchilla compute-optimal zone)"
    if tpp <= 200:
        return "Very Good for small deployed models (overtrained on purpose)"
    return "Good only with excellent data (diminishing returns)"


# ---------------------------------------------------------------- compute
def training_flops(parameters: int, tokens: float) -> float:
    """C ~= 6*N*D. Attention's quadratic term is ignored (small at
    context <= 8192 for these sizes); state this when quoting."""
    return 6.0 * parameters * tokens


def gpu_hours(flops: float, gpu: str = "A100", mfu: float = DEFAULT_MFU,
              num_gpus: int = 1) -> float:
    """hours = FLOPs / (peak * MFU * num_gpus) / 3600."""
    if gpu not in GPUS:
        raise ValueError(f"unknown GPU {gpu!r}; known: {sorted(GPUS)}")
    if not 0 < mfu <= 1 or num_gpus <= 0:
        raise ValueError("mfu must be in (0, 1], num_gpus > 0")
    achieved = GPUS[gpu]["peak_tflops"] * 1e12 * mfu * num_gpus
    return flops / achieved / 3600.0


def training_cost_usd(hours: float, gpu: str = "A100",
                      price_per_hour: float | None = None) -> float:
    """cost = gpu_hours * price. Default price is an ILLUSTRATIVE
    example (see GPUS); pass your provider's real price."""
    price = GPUS[gpu]["example_price_usd_hour"] if price_per_hour is None \
        else price_per_hour
    return hours * price


# ---------------------------------------------------------------- memory
def training_memory_gb(parameters: int, zero_stage: int = 0,
                       num_gpus: int = 1) -> dict:
    """Bytes/parameter for mixed-precision AdamW training:
    bf16 weights 2 + bf16 grads 2 + fp32 master weights 4
    + Adam m 4 + Adam v 4 = 16 bytes/param (before activations).
    ZeRO-1 shards optimizer states, ZeRO-2 also grads, ZeRO-3 also
    weights (Rajbhandari et al. 2020). Activations are extra and
    depend on batch*context*layers -- budget them separately.
    """
    if zero_stage not in (0, 1, 2, 3) or num_gpus <= 0:
        raise ValueError("zero_stage in 0..3, num_gpus > 0")
    weights, grads, master, adam = 2, 2, 4, 8
    if zero_stage >= 1:
        master, adam = master / num_gpus, adam / num_gpus
    if zero_stage >= 2:
        grads = grads / num_gpus
    if zero_stage >= 3:
        weights = weights / num_gpus
    per_param = weights + grads + master + adam
    return {"bytes_per_parameter": per_param,
            "gb_per_gpu": parameters * per_param / 1e9,
            "zero_stage": zero_stage, "num_gpus": num_gpus,
            "note": "excludes activations; add batch*ctx*layers*d*~20 bytes "
                    "without gradient checkpointing (rough, labelled)"}


def inference_memory_gb(parameters: int) -> dict:
    """Weights only: fp32 4 B, bf16/fp16 2 B, int8 1 B, int4 0.5 B
    per parameter. Add KV cache (below) + runtime overhead (~10-20%)."""
    return {"fp32_gb": parameters * 4 / 1e9,
            "bf16_gb": parameters * 2 / 1e9,
            "int8_gb": parameters * 1 / 1e9,
            "int4_gb": parameters * 0.5 / 1e9}


def kv_cache_gb(config: ModelConfig, context: int, batch: int = 1,
                bytes_per_value: int = 2) -> float:
    """KV bytes = 2 (K and V) * layers * kv_heads * head_dim
    * context * batch * bytes_per_value."""
    per_token = config.kv_cache_bytes_per_token(bytes_per_value)
    return per_token * context * batch / 1e9


def decode_tokens_per_second_upper_bound(parameters: int, gpu: str = "A100",
                                         bytes_per_parameter: float = 2.0) -> float:
    """Batch-1 decode is memory-bandwidth bound: every token reads all
    weights once, so tok/s <= bandwidth / weight_bytes. Real systems
    reach roughly 50-80% of this bound (labelled estimate)."""
    if gpu not in GPUS:
        raise ValueError(f"unknown GPU {gpu!r}")
    return GPUS[gpu]["bandwidth_gbs"] * 1e9 / (parameters * bytes_per_parameter)


# ---------------------------------------------------------------- predict
def predict_loss_perplexity(config: ModelConfig, tokens: float) -> dict:
    """Chinchilla-surface prediction. Loss is in nats/token on data
    like Chinchilla's; your corpus will differ. Perplexity = exp(loss).
    Bits per byte ~= loss / ln(2) / bytes_per_token (4 assumed)."""
    n = non_embedding_parameters(config)
    loss = chinchilla_loss(n, tokens)
    return {"non_embedding_parameters": n, "predicted_loss_nats": loss,
            "predicted_perplexity": math.exp(loss),
            "bits_per_byte_at_4_bytes_per_token": loss / math.log(2) / 4,
            "caveat": "Chinchilla fit estimate, not a guarantee; "
                      "data quality moves real loss a lot"}


def suggested_peak_lr(parameters: int) -> float:
    """Heuristic STARTING point (labelled): lr = 6e-4 * (1e8/N)^0.25.
    Gives ~6e-4 at 100M, ~3.4e-4 at 1B, ~2.1e-4 at 7B. Always run a
    small LR sweep; published recipes (LLaMA, GPT-3) bracket this."""
    return 6e-4 * (1e8 / parameters) ** 0.25


def suggested_batch_tokens(parameters: int) -> int:
    """Heuristic (labelled): batch_tokens = 0.5M * sqrt(N/1e8),
    capped at 8M. Critical batch size grows with model size
    (McCandlish et al. 2018, arXiv:1812.06162)."""
    return int(min(8_000_000, 524_288 * math.sqrt(parameters / 1e8)))


def plan(config: ModelConfig, tokens_per_parameter: float = 20.0,
         gpu: str = "A100", mfu: float = DEFAULT_MFU) -> dict:
    """One-call full plan for a config: params, data, FLOPs, time,
    cost, memory, predicted loss, inference speed bound, ratings."""
    params = config.parameter_count()
    data = dataset_plan(params, tokens_per_parameter)
    flops = training_flops(params, data["tokens"])
    hours = gpu_hours(flops, gpu, mfu)
    return {
        "parameters": params,
        "non_embedding_parameters": non_embedding_parameters(config),
        "dataset": data,
        "training_flops": flops,
        "gpu": gpu, "mfu_assumption": mfu,
        "gpu_hours": hours,
        "wall_clock_days_1_gpu": hours / 24,
        "example_cost_usd": training_cost_usd(hours, gpu),
        "training_memory_no_zero": training_memory_gb(params, 0, 1),
        "inference_memory": inference_memory_gb(params),
        "kv_cache_gb_full_context_batch1": kv_cache_gb(
            config, config.max_seq_len, 1),
        "decode_tok_s_upper_bound_bf16": decode_tokens_per_second_upper_bound(
            params, gpu),
        "prediction": predict_loss_perplexity(config, data["tokens"]),
        "suggested_peak_lr_heuristic": suggested_peak_lr(params),
        "suggested_batch_tokens_heuristic": suggested_batch_tokens(params),
        "fits_inference_bf16_on_gpu": inference_memory_gb(params)["bf16_gb"]
        < GPUS[gpu]["memory_gb"],
        "fits_training_no_zero_on_gpu":
        training_memory_gb(params, 0, 1)["gb_per_gpu"] < GPUS[gpu]["memory_gb"],
    }


def ladder_table(tokens_per_parameter: float = 20.0, gpu: str = "A100") -> list[dict]:
    """The 50M -> 10B ladder, every row computed by plan()."""
    rows = []
    for preset in SIZE_LADDER:
        row = plan(preset.config, tokens_per_parameter, gpu)
        row["name"] = preset.name
        row["capability_prediction"] = preset.capability
        row["best_for"] = preset.best_for
        c = preset.config
        row["architecture"] = {
            "vocab": c.vocab_size, "hidden": c.hidden_size,
            "layers": c.num_layers, "heads": c.num_heads,
            "kv_heads": c.num_kv_heads, "intermediate": c.intermediate_size,
            "context": c.max_seq_len, "tie_embeddings": c.tie_embeddings}
        rows.append(row)
    return rows


def rate_for_use_case(name: str, use_case: str) -> str:
    """Stated-criteria ratings. Criteria: free Colab T4 = must train in
    <~12h sessions and fit 16GB; phone = int4 weights <~2GB;
    chatbot = >=500M for usable chat; research = any size teaches,
    bigger only with budget."""
    table = {
        #            free_colab   phone      chatbot    research
        "50M":  ("Recommended", "Very Good", "Bad", "Recommended"),
        "100M": ("Recommended", "Very Good", "Bad", "Recommended"),
        "250M": ("Good", "Very Good", "Bad", "Good"),
        "500M": ("Good", "Good", "Good", "Good"),
        "1B":   ("Bad", "Good", "Good", "Good"),
        "3B":   ("Bad", "Good", "Very Good", "Good"),
        "7B":   ("Bad", "Bad", "Very Good", "Good"),
        "10B":  ("Bad", "Bad", "Very Good", "Good"),
    }
    cols = {"free_colab": 0, "phone": 1, "chatbot": 2, "research": 3}
    if name not in table or use_case not in cols:
        raise ValueError(f"unknown size/use_case: {name!r}/{use_case!r}")
    return table[name][cols[use_case]]
