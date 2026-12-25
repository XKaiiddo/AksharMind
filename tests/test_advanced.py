"""Advanced features: prediction, embeddings, grammar, LoRA, DPO, MoE,
tools, data cleaning, compute planning, API response shape."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from model_from_scratch import (  # noqa: E402
    ByteTokenizer,
    LanguageModel,
    LoRALinear,
    ModelConfig,
    analogy,
    apply_lora,
    calculator,
    chinchilla_tokens,
    cosine_similarity,
    dpo_loss,
    estimate_hours,
    exact_dedupe,
    execute_tool_call,
    grammar_pair_accuracy,
    multiple_choice_accuracy,
    near_dedupe,
    nearest_tokens,
    next_token_distribution,
    parse_tool_call,
    quality_filter,
    sentence_logprob,
    trainable_parameter_count,
    training_flops,
)


def tiny_model(**overrides) -> LanguageModel:
    config = ModelConfig(
        vocab_size=264, hidden_size=64, num_layers=2, num_heads=4,
        num_kv_heads=2, intermediate_size=128, max_seq_len=128, **overrides,
    )
    torch.manual_seed(0)
    return LanguageModel(config)


def test_next_token_distribution_probabilities_and_entropy():
    model, tok = tiny_model(), ByteTokenizer()
    candidates, entropy = next_token_distribution(model, tok, "Hello", top_k=5)
    assert len(candidates) == 5
    assert all(0.0 < c.probability < 1.0 for c in candidates)
    assert candidates[0].probability >= candidates[-1].probability
    # Untrained model guesses near-uniformly: entropy close to log2(264)=8.04.
    assert entropy > 6.0
    _, sharp_entropy = next_token_distribution(
        model, tok, "Hello", top_k=5, temperature=0.1
    )
    assert sharp_entropy < entropy  # low temperature sharpens


def test_sentence_logprob_and_grammar_pairs_run():
    model, tok = tiny_model(), ByteTokenizer()
    total, mean, count = sentence_logprob(model, tok, "The cat sits.")
    assert count == len("The cat sits.") - 1
    assert math.isclose(mean, total / count)
    accuracy, results = grammar_pair_accuracy(
        model, tok, [("She goes home.", "She go home.")]
    )
    assert accuracy in (0.0, 1.0) and len(results) == 1


def test_multiple_choice_scoring():
    model, tok = tiny_model(), ByteTokenizer()
    accuracy, results = multiple_choice_accuracy(
        model, tok,
        [{"prompt": "The capital of France is",
          "choices": [" Paris", " London"], "answer": 0}],
    )
    assert accuracy in (0.0, 1.0)
    assert len(results[0]["scores"]) == 2


def test_embeddings_neighbours_analogy_cosine():
    model, tok = tiny_model(), ByteTokenizer()
    neighbours = nearest_tokens(model, tok, "k", top_k=5)
    assert len(neighbours) == 5
    assert all(-1.0 <= sim <= 1.0 for _, sim in neighbours)
    result = analogy(model, tok, "m", "k", "w", top_k=3)
    assert len(result) == 3
    assert cosine_similarity(model, tok, "a", "a") == torch.tensor(1.0).item() or \
        abs(cosine_similarity(model, tok, "a", "a") - 1.0) < 1e-5


def test_lora_starts_as_identity_and_merges():
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 16, bias=False)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(3, 16)
    # B=0 at init: output identical to base.
    assert torch.allclose(lora(x), base(x), atol=1e-6)
    with torch.no_grad():
        lora.lora_b.normal_()
    merged = lora.merge()
    assert torch.allclose(merged(x), lora(x), atol=1e-5)


def test_apply_lora_freezes_base():
    model = tiny_model()
    replaced = apply_lora(model, rank=4)
    assert replaced == 4  # q_proj + v_proj in 2 layers
    trainable = trainable_parameter_count(model)
    assert 0 < trainable < model.num_parameters() // 4


def test_dpo_loss_at_no_preference_is_log2():
    zero = torch.tensor(0.0)
    loss, chosen_reward, rejected_reward = dpo_loss(zero, zero, zero, zero)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-5)
    assert chosen_reward.item() == rejected_reward.item() == 0.0
    # Chosen preferred by policy over reference -> lower loss.
    better, _, _ = dpo_loss(
        torch.tensor(-1.0), torch.tensor(-3.0),
        torch.tensor(-2.0), torch.tensor(-2.0),
    )
    assert better.item() < loss.item()


def test_moe_forward_aux_loss_and_param_counts():
    config = ModelConfig(
        vocab_size=264, hidden_size=64, num_layers=2, num_heads=4,
        num_kv_heads=2, intermediate_size=64, max_seq_len=64,
        num_experts=4, experts_per_token=2,
    )
    model = LanguageModel(config)
    assert model.num_parameters() == config.parameter_count()
    assert config.active_parameter_count() < config.parameter_count()
    idx = torch.randint(0, 264, (2, 16))
    logits, loss, _ = model(idx, targets=idx)
    assert logits.shape == (2, 16, 264)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()  # router receives gradients through aux + gating


def test_tools_calculator_and_parsing():
    assert calculator("17 * (24 + 3)") == 459.0
    assert calculator("-2 ** 3") == -8.0
    for bad in ("__import__('os')", "open('x')", "1; 2"):
        try:
            calculator(bad)
            raise AssertionError(f"should reject {bad!r}")
        except Exception:
            pass
    call = parse_tool_call(
        'Sure! <tool_call>{"name": "calculator", '
        '"arguments": {"expression": "2+2"}}</tool_call>'
    )
    assert execute_tool_call(call) == {"result": 4.0}
    assert parse_tool_call("no tool here") is None


def test_data_cleaning():
    docs = ["The quick brown fox jumps over the lazy dog near the river bank today.",
            "the quick brown fox jumps over the lazy dog near the river bank today.",
            "short",
            "A completely different document about mountains and rivers and snow."]
    kept, dropped = exact_dedupe(docs)
    assert dropped == 1 and len(kept) == 3
    kept, dropped = quality_filter(docs, min_chars=50)
    assert dropped == 1
    near = [docs[0], docs[0].replace("today", "tomorrow"), docs[3]]
    kept, dropped = near_dedupe(near, threshold=0.7)
    assert dropped == 1 and len(kept) == 2


def test_compute_planning():
    assert training_flops(100_000_000, 10_000_000_000) == 6e18
    assert math.isclose(estimate_hours(3600 * 1000, 1000), 1.0)
    assert chinchilla_tokens(98_531_904) == 98_531_904 * 20


def test_api_chat_response_shape():
    from serve_api import build_chat_response

    response = build_chat_response("Hello!", "aksharmind", "stop")
    assert response["object"] == "chat.completion"
    assert response["choices"][0]["message"]["content"] == "Hello!"
    assert response["choices"][0]["finish_reason"] == "stop"
    truncated = build_chat_response("partial", "aksharmind", "length")
    assert truncated["choices"][0]["finish_reason"] == "length"
