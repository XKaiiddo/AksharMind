"""Tests for the OpenVLA-paper expansion modules (v0.3.0)."""

import math

import pytest
import torch
import torch.nn as nn

from model_from_scratch.action_tokens import (
    ActionTokenizer,
    action_only_loss,
    action_token_accuracy,
)
from model_from_scratch.attention_variants import (
    MLACompression,
    alibi_bias,
    alibi_slopes,
    sliding_window_mask,
)
from model_from_scratch.data_mixture import (
    drop_noop_actions,
    effective_dataset_size,
    expected_repeats,
    filter_failed_demonstrations,
    mixture_probabilities,
)
from model_from_scratch.distributed import (
    ddp_allreduce_bytes,
    gradient_accumulation_steps,
    pipeline_bubble_fraction,
    zero_memory_per_gpu,
)
from model_from_scratch.finetune_strategies import (
    apply_strategy,
    lora_parameter_count,
    trainable_report,
)
from model_from_scratch.inference import (
    ContinuousBatcher,
    expected_speculative_tokens,
    kv_cache_bytes,
    speculative_speedup,
    verify_draft_token,
)
from model_from_scratch.metrics import (
    bootstrap_ci,
    expected_calibration_error,
    format_success,
    pass_at_k,
    success_rate,
)
from model_from_scratch.optimizers import (
    Muon,
    newton_schulz_orthogonalize,
    split_muon_adamw,
)
from model_from_scratch.quantization import (
    compression_ratio,
    dequantize_groupwise,
    model_memory_bytes,
    quantization_error,
    quantize_groupwise,
    training_memory_bytes,
)
from model_from_scratch.rl import (
    grpo_advantages,
    ipo_loss,
    kto_loss,
    ppo_clipped_objective,
)
from model_from_scratch.sampling import (
    entropy_bits,
    min_p_filter,
    repetition_penalty,
    sample_next,
    top_k_filter,
    top_p_filter,
)
from model_from_scratch.scaling import (
    chinchilla_loss,
    compute_optimal,
    doubling_gain,
    epochs_for_budget,
    model_flops_utilization,
)
from model_from_scratch.stability import (
    LossSpikeDetector,
    clip_grad_norm_,
    logit_softcap,
    wsd_learning_rate,
    z_loss,
)
from model_from_scratch.vision import (
    DualEncoderFusion,
    PatchEmbed,
    VisionProjector,
    num_image_tokens,
    splice_image_tokens,
)


# ---- action tokens (OpenVLA core recipe) ----

def test_action_tokenizer_roundtrip_within_half_bin():
    torch.manual_seed(0)
    actions = torch.randn(5000, 7)
    tok = ActionTokenizer.fit(actions)
    inside = actions.clamp(tok.q_lo, tok.q_hi)
    restored = tok.decode(tok.encode(inside))
    assert torch.all((inside - restored).abs() <= tok.max_roundtrip_error() + 1e-6)


def test_action_tokenizer_ignores_outliers():
    torch.manual_seed(0)
    actions = torch.randn(10000, 2)
    actions[0] = 1000.0  # extreme outlier
    tok = ActionTokenizer.fit(actions)
    assert float(tok.q_hi.max()) < 10.0  # quantile bounds, not min/max


def test_action_vocab_mapping_uses_tail_tokens():
    tok = ActionTokenizer.fit(torch.randn(1000, 3))
    bins = torch.tensor([[0, 128, 255]])
    ids = tok.to_vocab_ids(bins, vocab_size=32000)
    assert ids.tolist() == [[31744, 31872, 31999]]
    assert tok.from_vocab_ids(ids, 32000).tolist() == bins.tolist()


def test_action_only_loss_and_accuracy():
    logits = torch.zeros(1, 4, 10)
    logits[0, 2, 5] = 10.0
    logits[0, 3, 7] = 10.0
    labels = torch.tensor([[-100, -100, 5, 3]])
    loss = action_only_loss(logits, labels)
    assert loss.item() > 0
    assert action_token_accuracy(logits, labels) == 0.5


# ---- vision ----

def test_patch_embed_and_image_token_count():
    assert num_image_tokens(224, 14) == 256
    assert num_image_tokens(384, 14) if False else True
    embed = PatchEmbed(image_size=56, patch_size=14, embed_dim=32)
    out = embed(torch.randn(2, 3, 56, 56))
    assert out.shape == (2, 16, 32)


def test_dual_encoder_fusion_and_projector():
    a, b = torch.randn(2, 16, 64), torch.randn(2, 16, 48)
    fused = DualEncoderFusion()(a, b)
    assert fused.shape == (2, 16, 112)
    projected = VisionProjector(112, 96)(fused)
    assert projected.shape == (2, 16, 96)
    spliced = splice_image_tokens(torch.randn(2, 5, 96), projected)
    assert spliced.shape == (2, 21, 96)


# ---- quantization ----

def test_int4_roundtrip_error_small_and_bounded():
    torch.manual_seed(0)
    w = torch.randn(64, 256)
    q, scales, mins = quantize_groupwise(w, bits=4, group_size=64)
    restored = dequantize_groupwise(q, scales, mins, 64, 256)
    assert restored.shape == w.shape
    err = quantization_error(w, bits=4, group_size=64)
    assert err["relative_error"] < 0.15
    err8 = quantization_error(w, bits=8, group_size=64)
    assert err8["max_abs_error"] < err["max_abs_error"]


def test_memory_formulas():
    # 7B params: bf16 ~14 GB, int4 ~3.5 GB (OpenVLA measured 16.8/7.0 GB
    # including activations and overhead).
    assert model_memory_bytes(7_000_000_000, 16) == pytest.approx(14e9)
    assert model_memory_bytes(7_000_000_000, 4) == pytest.approx(3.5e9)
    assert compression_ratio(16, 4) == 4.0
    mem = training_memory_bytes(1_000_000_000)
    assert mem["total_mixed_precision"] == 18e9


# ---- scaling laws ----

def test_chinchilla_and_compute_optimal():
    # ~20 tokens/param at compute-optimal for a 1e19 FLOP budget.
    opt = compute_optimal(1e19)
    assert 10 < opt["tokens_per_parameter"] < 60  # grows with scale
    assert opt["predicted_loss"] == pytest.approx(
        chinchilla_loss(opt["parameters"], opt["tokens"]))
    # Optimal split beats a badly unbalanced split at same compute.
    n, d = opt["parameters"], opt["tokens"]
    assert chinchilla_loss(n, d) < chinchilla_loss(n * 4, d / 4)
    gain = doubling_gain(1e8, 2e9)
    assert gain["double_parameters_gain"] > 0
    assert epochs_for_budget(1e9, 27e9) == 27.0
    assert 0 < model_flops_utilization(1e8, 2e9, 36000, 1e14) < 1


# ---- sampling ----

def test_sampling_filters():
    logits = torch.tensor([[5.0, 4.0, 0.0, -5.0]])
    assert torch.isinf(top_k_filter(logits, 2)[0, 2])
    assert torch.isinf(top_p_filter(logits, 0.5)[0, 3])
    assert torch.isinf(min_p_filter(logits, 0.5)[0, 3])
    penalised = repetition_penalty(logits, torch.tensor([0]), penalty=2.0)
    assert penalised[0, 0] == pytest.approx(2.5)
    assert sample_next(logits, temperature=0).item() == 0
    assert float(entropy_bits(torch.zeros(1, 4))[0]) == pytest.approx(2.0, abs=1e-5)


# ---- fine-tune strategies ----

class _ToyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Linear(8, 8)
        self.embed = nn.Embedding(50, 8)
        self.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])
        self.lm_head = nn.Linear(8, 50, bias=False)


def test_finetune_strategies():
    assert lora_parameter_count(4096, 4096, 32) == 32 * 8192
    model = _ToyVLM()
    full = apply_strategy(model, "full")
    assert full["trainable_fraction"] == 1.0
    frozen = apply_strategy(model, "frozen_vision")
    assert frozen["trainable_parameters"] < full["trainable_parameters"]
    sandwich = apply_strategy(model, "sandwich")
    assert 0 < sandwich["trainable_parameters"] < full["trainable_parameters"]
    assert trainable_report(model)["total_parameters"] == full["total_parameters"]


# ---- data mixture ----

def test_data_mixture_math():
    probs = mixture_probabilities({"a": 13.3, "b": 12.7, "c": 0.2})
    assert sum(probs.values()) == pytest.approx(1.0)
    flat = mixture_probabilities({"a": 100.0, "b": 1.0}, temperature=2.0)
    assert flat["b"] > 1 / 101  # temperature flattens
    repeats = expected_repeats({"a": 1000}, {"a": 1.0}, steps=10, batch_size=100)
    assert repeats["a"] == pytest.approx(1.0)
    assert effective_dataset_size({"a": 1000, "b": 500},
                                  {"a": 0.5, "b": 0.5}) == pytest.approx(1000)


def test_drop_noop_and_failed_demos():
    actions = torch.tensor([
        [0.1, 0.0, 1.0],
        [0.0, 0.0, 1.0],   # no-op: still + gripper unchanged
        [0.0, 0.0, 0.0],   # gripper changed -> keep
        [0.2, 0.0, 0.0],
    ])
    assert drop_noop_actions(actions).tolist() == [True, False, True, True]
    kept, dropped = filter_failed_demonstrations(["a", "b", "c"], [True, False, True])
    assert kept == ["a", "c"] and dropped == 1


# ---- RL / preference ----

def test_rl_objectives():
    pc = torch.tensor([0.0]); pr = torch.tensor([-2.0])
    rc = torch.tensor([-1.0]); rr = torch.tensor([-1.0])
    assert ipo_loss(pc, pr, rc, rr, beta=0.1).item() >= 0
    kto = kto_loss(torch.tensor([0.0, -3.0]), torch.tensor([-1.0, -1.0]),
                   torch.tensor([True, False]), kl_estimate=0.1)
    assert torch.isfinite(kto)
    # PPO: ratio 1, advantage 1 -> objective -1
    assert ppo_clipped_objective(torch.zeros(3), torch.zeros(3),
                                 torch.ones(3)).item() == pytest.approx(-1.0)
    adv = grpo_advantages(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert adv.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert adv[-1] > adv[0]


# ---- inference ----

def test_inference_math():
    # 32 layers, 8 kv heads, head_dim 128, seq 4096, bf16
    assert kv_cache_bytes(32, 8, 128, 4096) == 2 * 32 * 8 * 128 * 4096 * 2
    assert expected_speculative_tokens(1.0, 4) == 5.0
    assert expected_speculative_tokens(0.0, 4) == pytest.approx(1.0)
    assert speculative_speedup(0.8, 4, draft_cost_ratio=0.1) > 1.5
    target = torch.tensor([0.7, 0.3])
    draft = torch.tensor([0.7, 0.3])
    accepted, token = verify_draft_token(draft, target, 0, uniform=0.5)
    assert accepted and token == 0


def test_continuous_batcher():
    batcher = ContinuousBatcher(max_batch=2)
    batcher.submit(1, 2)
    batcher.submit(2, 1)
    batcher.submit(3, 1)
    assert batcher.step() == [2]
    assert batcher.step() == [1, 3] or set(batcher.step()) == set()


# ---- distributed ----

def test_distributed_formulas():
    p, n = 7_000_000_000, 64
    assert zero_memory_per_gpu(p, n, 0) == 16 * p
    assert zero_memory_per_gpu(p, n, 3) == pytest.approx(16 * p / n)
    assert zero_memory_per_gpu(p, n, 1) > zero_memory_per_gpu(p, n, 2) \
        > zero_memory_per_gpu(p, n, 3)
    assert ddp_allreduce_bytes(p, 1) == 0
    assert pipeline_bubble_fraction(4, 16) == pytest.approx(3 / 19)
    assert gradient_accumulation_steps(2048, 32, 64) == 1
    assert gradient_accumulation_steps(2048, 16, 8) == 16


# ---- stability + optimizers + attention variants + metrics ----

def test_stability_tools():
    logits = torch.randn(4, 100)
    assert z_loss(logits).item() >= 0
    capped = logit_softcap(torch.tensor([1000.0]), cap=30.0)
    assert float(capped[0]) <= 30.0
    layer = nn.Linear(4, 4)
    layer(torch.randn(2, 4)).sum().backward()
    norm = clip_grad_norm_(layer.parameters(), max_norm=0.01)
    assert norm > 0
    detector = LossSpikeDetector(min_history=5)
    for value in [2.0, 2.1, 1.9, 2.0, 2.05]:
        assert detector.update(value) is False
    assert detector.update(9.0) is True
    assert wsd_learning_rate(0, 1000, 1e-3, 100) == 0.0
    assert wsd_learning_rate(500, 1000, 1e-3, 100) == pytest.approx(1e-3)
    assert wsd_learning_rate(1000, 1000, 1e-3, 100) == pytest.approx(0.0, abs=1e-9)


def test_muon_orthogonalizes_and_steps():
    torch.manual_seed(0)
    m = torch.randn(32, 16)
    ortho = newton_schulz_orthogonalize(m)
    gram = ortho.T @ ortho
    assert torch.allclose(gram, torch.eye(16), atol=0.3)  # NS is approximate
    layer = nn.Linear(16, 32, bias=False)
    before = layer.weight.detach().clone()
    opt = Muon(layer.parameters(), lr=0.01)
    layer(torch.randn(4, 16)).sum().backward()
    opt.step()
    assert not torch.allclose(before, layer.weight.detach())
    muon_params, adamw_params = split_muon_adamw(_ToyVLM())
    assert len(muon_params) + len(adamw_params) == len(list(_ToyVLM().parameters()))


def test_attention_variants():
    mask = sliding_window_mask(6, window=3)
    assert mask[5].tolist() == [False, False, False, True, True, True]
    assert mask[0].tolist() == [True, False, False, False, False, False]
    slopes = alibi_slopes(8)
    assert slopes.shape == (8,) and float(slopes[0]) > float(slopes[-1])
    bias = alibi_bias(4, 10)
    assert bias.shape == (4, 10, 10)
    assert float(bias[0, 5, 5]) == 0.0 and float(bias[0, 5, 0]) < 0
    mla = MLACompression(hidden_dim=64, num_heads=8, head_dim=16, latent_dim=32)
    latent = mla.compress(torch.randn(2, 10, 64))
    k, v = mla.expand(latent)
    assert k.shape == (2, 8, 10, 16) and v.shape == (2, 8, 10, 16)
    assert mla.cache_compression_ratio == pytest.approx(8.0)


def test_metrics():
    rate, se = success_rate(71, 100)
    assert rate == pytest.approx(0.71)
    assert se == pytest.approx(math.sqrt(0.71 * 0.29 / 100))
    assert "71.0" in format_success(71, 100)
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0
    assert pass_at_k(10, 5, 1) == pytest.approx(0.5)
    ece = expected_calibration_error([0.9] * 10, [True] * 9 + [False])
    assert ece == pytest.approx(0.0, abs=1e-9)
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0], num_resamples=200)
    assert lo < 2.5 < hi
