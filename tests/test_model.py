"""Model correctness tests.

These are the checks that catch the mistakes people mock you for: wrong
parameter counts, broken causal masking, KV-cache drift, label leakage.
Run them before every release: ``pytest -q``
"""

import math

import pytest
import torch

from model_from_scratch import LanguageModel, ModelConfig

TINY = ModelConfig(
    vocab_size=264, hidden_size=64, num_layers=2, num_heads=4,
    num_kv_heads=2, intermediate_size=176, max_seq_len=64, rope_theta=10000.0,
)


def test_flagship_parameter_count_is_exact():
    config = ModelConfig()  # flagship defaults
    assert config.parameter_count() == 98_531_904
    with torch.device("meta"):
        model = LanguageModel(config)
    assert model.num_parameters() == 98_531_904


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(vocab_size=8192, hidden_size=512, num_layers=12, num_heads=8,
             num_kv_heads=4, intermediate_size=1408, max_seq_len=1024),
        dict(vocab_size=49152, hidden_size=1024, num_layers=36, num_heads=16,
             num_kv_heads=4, intermediate_size=3072, max_seq_len=1024),
        dict(vocab_size=1000, hidden_size=128, num_layers=3, num_heads=4,
             num_kv_heads=4, intermediate_size=352, max_seq_len=128,
             tie_embeddings=False),
    ],
)
def test_parameter_formula_matches_real_model(kwargs):
    config = ModelConfig(**kwargs)
    with torch.device("meta"):
        model = LanguageModel(config)
    assert model.num_parameters() == config.parameter_count()


def test_config_validation():
    with pytest.raises(ValueError):
        ModelConfig(hidden_size=100, num_heads=8)  # not divisible
    with pytest.raises(ValueError):
        ModelConfig(num_heads=9, num_kv_heads=4)  # GQA groups must divide
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"vocab_size": 100, "nonsense": 1})


def test_forward_shapes_and_step0_loss():
    torch.manual_seed(0)
    model = LanguageModel(TINY).eval()
    idx = torch.randint(0, TINY.vocab_size, (2, 16))
    targets = torch.randint(0, TINY.vocab_size, (2, 16))  # independent of idx
    logits, loss, _ = model(idx, targets)
    assert logits.shape == (2, 16, TINY.vocab_size)
    # Random weights => loss near ln(vocab). Far above = bad init,
    # far below = the model can see the answer (label leakage).
    assert abs(float(loss) - math.log(TINY.vocab_size)) < 1.0


def test_causal_mask_future_cannot_change_past():
    torch.manual_seed(0)
    model = LanguageModel(TINY).eval()
    idx = torch.randint(0, TINY.vocab_size, (1, 12))
    changed = idx.clone()
    changed[0, -1] = (changed[0, -1] + 1) % TINY.vocab_size
    with torch.no_grad():
        logits_a, _, _ = model(idx)
        logits_b, _, _ = model(changed)
    # Only the last position may differ.
    assert torch.allclose(logits_a[:, :-1], logits_b[:, :-1], atol=1e-6)


def test_kv_cache_matches_uncached():
    torch.manual_seed(0)
    model = LanguageModel(TINY).eval()
    idx = torch.randint(0, TINY.vocab_size, (1, 10))
    with torch.no_grad():
        full_logits, _, _ = model(idx)
        _, _, cache = model(idx[:, :6], use_cache=True)
        step_logits, _, _ = model(idx[:, 6:7], past_key_values=cache, use_cache=True)
    assert torch.allclose(full_logits[:, 6], step_logits[:, 0], atol=1e-5)


def test_generate_length_and_finish_reason():
    torch.manual_seed(0)
    model = LanguageModel(TINY).eval()
    idx = torch.tensor([[72, 101, 108, 108, 111]])
    out, reason = model.generate(idx, max_new_tokens=8, temperature=0.0)
    assert out.shape[1] == idx.shape[1] + 8
    assert reason == "length"


def test_generate_stops_on_eos():
    torch.manual_seed(0)
    model = LanguageModel(TINY).eval()
    idx = torch.tensor([[72, 101, 108, 108, 111]])
    greedy, _ = model.generate(idx, max_new_tokens=1, temperature=0.0)
    first_token = int(greedy[0, -1])
    out, reason = model.generate(
        idx, max_new_tokens=8, temperature=0.0, eos_token_id=first_token
    )
    assert reason == "stop"
    assert out.shape[1] == idx.shape[1] + 1


def test_overfit_one_batch():
    """The single most useful debugging test in deep learning.

    If a model cannot memorise one tiny batch, the bug is in your code --
    not in your data, your learning rate, or your GPU budget.
    """
    torch.manual_seed(0)
    model = LanguageModel(TINY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    first = None
    for _ in range(60):
        optimizer.zero_grad()
        _, loss, _ = model(x, y)
        loss.backward()
        optimizer.step()
        if first is None:
            first = float(loss)
    assert float(loss) < first * 0.5


def test_context_limit_is_enforced():
    model = LanguageModel(TINY).eval()
    too_long = torch.zeros((1, TINY.max_seq_len + 1), dtype=torch.long)
    with pytest.raises(ValueError):
        model(too_long)
