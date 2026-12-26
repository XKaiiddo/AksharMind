"""Planning calculator: every formula checked against hand arithmetic."""
import math

import pytest

from model_from_scratch.planning import (
    SIZE_LADDER, dataset_plan, decode_tokens_per_second_upper_bound,
    gpu_hours, inference_memory_gb, kv_cache_gb, ladder_table,
    non_embedding_parameters, plan, predict_loss_perplexity,
    rate_for_use_case, rate_tokens_per_parameter, suggested_batch_tokens,
    suggested_peak_lr, training_cost_usd, training_flops,
    training_memory_gb,
)


def test_flagship_exact_params_and_tokens():
    flagship = SIZE_LADDER[1].config
    assert flagship.parameter_count() == 98_531_904
    d = dataset_plan(98_531_904, 20)
    assert d["tokens"] == 98_531_904 * 20
    assert d["text_gb_at_4_bytes_per_token"] == pytest.approx(7.88255232)
    assert "Recommended" in d["rating"]


def test_ratings_criteria():
    assert rate_tokens_per_parameter(2).startswith("Bad")
    assert rate_tokens_per_parameter(20).startswith("Recommended")
    assert rate_tokens_per_parameter(100).startswith("Very Good")
    assert rate_for_use_case("100M", "free_colab") == "Recommended"
    assert rate_for_use_case("7B", "free_colab") == "Bad"
    assert rate_for_use_case("7B", "chatbot") == "Very Good"
    with pytest.raises(ValueError):
        rate_for_use_case("7B", "moon")


def test_flops_and_gpu_hours_formula():
    assert training_flops(100_000_000, 2_000_000_000) == 1.2e18
    # 1.2e18 FLOPs on A100 (312 TFLOPS peak) at 35% MFU
    expected = 1.2e18 / (312e12 * 0.35) / 3600
    assert gpu_hours(1.2e18, "A100", 0.35) == pytest.approx(expected)
    assert training_cost_usd(10, "A100", 2.0) == 20.0
    with pytest.raises(ValueError):
        gpu_hours(1e18, "RTX-UNKNOWN")


def test_memory_formulas():
    m = training_memory_gb(1_000_000_000, zero_stage=0)
    assert m["bytes_per_parameter"] == 16
    assert m["gb_per_gpu"] == pytest.approx(16.0)
    z3 = training_memory_gb(1_000_000_000, zero_stage=3, num_gpus=8)
    assert z3["gb_per_gpu"] == pytest.approx(16 / 8)
    inf = inference_memory_gb(7_000_000_000)
    assert inf["bf16_gb"] == pytest.approx(14.0)
    assert inf["int4_gb"] == pytest.approx(3.5)


def test_kv_cache_and_decode_bound():
    cfg = SIZE_LADDER[1].config  # 24 layers, 3 KV heads, head_dim 64
    per_token = 2 * 24 * 3 * 64 * 2
    assert kv_cache_gb(cfg, 2048, 1) == pytest.approx(per_token * 2048 / 1e9)
    # A100 bandwidth 1935 GB/s reading 14 GB of bf16 weights per token
    assert decode_tokens_per_second_upper_bound(7e9, "A100") == \
        pytest.approx(1935e9 / 14e9)


def test_prediction_loss_perplexity_consistent():
    cfg = SIZE_LADDER[1].config
    p = predict_loss_perplexity(cfg, 2e9)
    assert p["non_embedding_parameters"] == 98_531_904 - 32768 * 576
    assert p["predicted_perplexity"] == pytest.approx(
        math.exp(p["predicted_loss_nats"]))
    assert 3.0 < p["predicted_loss_nats"] < 4.0
    # more data -> lower predicted loss, always
    assert predict_loss_perplexity(cfg, 2e10)["predicted_loss_nats"] < \
        p["predicted_loss_nats"]


def test_heuristics_labelled_and_monotonic():
    assert suggested_peak_lr(100_000_000) == pytest.approx(6e-4)
    assert suggested_peak_lr(7_000_000_000) < suggested_peak_lr(100_000_000)
    assert suggested_batch_tokens(100_000_000) == 524_288
    assert suggested_batch_tokens(10_000_000_000) <= 8_000_000


def test_ladder_50m_to_10b_monotonic():
    rows = ladder_table()
    assert [r["name"] for r in rows] == \
        ["50M", "100M", "250M", "500M", "1B", "3B", "7B", "10B"]
    params = [r["parameters"] for r in rows]
    assert params == sorted(params)
    assert params[0] > 45e6 and params[-1] > 10e9
    losses = [r["prediction"]["predicted_loss_nats"] for r in rows]
    assert losses == sorted(losses, reverse=True)
    for r in rows:  # every row fully computed, nothing blank
        assert r["gpu_hours"] > 0 and r["example_cost_usd"] > 0
        assert r["capability_prediction"] and r["best_for"]


def test_plan_fits_flags():
    small = plan(SIZE_LADDER[1].config, gpu="T4")
    assert small["fits_training_no_zero_on_gpu"] is True
    big = plan(SIZE_LADDER[6].config, gpu="A100")  # 7B, 113 GB train state
    assert big["fits_training_no_zero_on_gpu"] is False
    assert big["fits_inference_bf16_on_gpu"] is True
    assert non_embedding_parameters(SIZE_LADDER[6].config) < \
        SIZE_LADDER[6].config.parameter_count()
