"""Hand-checked values for the memory and speed formulas."""
import math

import pytest

from inference_sizer.formulas import (EngineConfig, Efficiency, kv_bytes_per_token,
                                      kv_bytes_per_token_per_gpu, memory_plan, step_flops,
                                      step_time, weight_bytes_read, weights_bytes,
                                      prefill_time_alone, bandwidth_utilization)
from inference_sizer.gpus import GPUS, get_gpu
from inference_sizer.models import MODELS, WEIGHT_FORMATS, ModelSpec, get_model

BF16 = WEIGHT_FORMATS["bf16"]
FP8 = WEIGHT_FORMATS["fp8"]
INT4 = WEIGHT_FORMATS["int4"]


def test_kv_per_token_matches_pagedattention_opt13b_example():
    # PagedAttention paper: OPT-13B, 40 layers, hidden 5120, fp16 -> 800 KB per token.
    opt13b = ModelSpec("OPT-13B", 13e9, 40, 5120, 40, 40, 128, 50272, 20480)
    assert kv_bytes_per_token(opt13b, "fp16") == 2 * 40 * 5120 * 2 == 819_200


def test_kv_per_token_llama():
    assert kv_bytes_per_token(get_model("llama-3.1-8b")) == 2 * 32 * 8 * 128 * 2 == 131_072
    assert kv_bytes_per_token(get_model("llama-3.1-70b")) == 327_680
    assert kv_bytes_per_token(get_model("llama-3.1-70b"), "fp8") == 163_840


def test_kv_per_gpu_splits_heads_and_replicates_past_head_count():
    m = get_model("llama-3.1-70b")  # 8 KV heads
    assert kv_bytes_per_token_per_gpu(m, "bf16", 2) == kv_bytes_per_token(m) / 2
    assert kv_bytes_per_token_per_gpu(m, "bf16", 8) == kv_bytes_per_token(m) / 8
    q = get_model("qwen3-30b-a3b")  # 4 KV heads -> at TP 8 each GPU still holds one
    assert kv_bytes_per_token_per_gpu(q, "bf16", 8) == kv_bytes_per_token(q) / 4


def test_weights_bf16_is_two_bytes_per_param():
    m = get_model("llama-3.1-8b")
    assert weights_bytes(m, BF16) == pytest.approx(16.06e9)


def test_quantized_weights_keep_embeddings_16bit():
    m = get_model("llama-3.1-8b")
    emb = 2 * 128256 * 4096
    assert weights_bytes(m, FP8) == pytest.approx((m.n_params - emb) * 1 + emb * 2)
    assert weights_bytes(m, INT4) < weights_bytes(m, FP8) < weights_bytes(m, BF16)


def test_memory_plan_70b_does_not_fit_one_h100_in_bf16_but_does_on_two():
    m = get_model("llama-3.1-70b")
    assert not memory_plan(m, get_gpu("H100"), BF16, "bf16", 1).fits
    plan2 = memory_plan(m, get_gpu("H100"), BF16, "bf16", 2)
    # Tight: about 2.5 GB per GPU left for the KV cache, ~15k tokens.
    assert plan2.fits and 10_000 < plan2.kv_tokens < 20_000
    assert plan2.kv_tokens % 16 == 0


def test_memory_plan_adds_up():
    m, g = get_model("llama-3.1-8b"), get_gpu("H100")
    p = memory_plan(m, g, BF16, "bf16", 1)
    parts = p.weights_per_gpu + p.activations_per_gpu + p.sampler_per_gpu + p.fixed_overhead_per_gpu
    assert p.budget_per_gpu == pytest.approx(0.9 * g.usable_memory_bytes)
    assert p.kv_pool_per_gpu == pytest.approx(p.budget_per_gpu - parts)
    assert p.kv_tokens * p.kv_bytes_per_token_per_gpu <= p.kv_pool_per_gpu


def test_decode_at_batch_one_is_memory_bound():
    m, g = get_model("llama-3.1-8b"), get_gpu("H100")
    eff = Efficiency(bandwidth=1.0, compute=1.0, step_overhead_s=0.0)
    t = step_time(m, g, BF16, "bf16", 1, 1, 1000, eff=eff)
    expected = (weight_bytes_read(m, BF16, 1) + 1000 * 131072) / 3.35e12
    assert t == pytest.approx(expected)


def test_large_prefill_is_compute_bound_and_scales_with_tokens():
    m, g = get_model("llama-3.1-8b"), get_gpu("H100")
    eff = Efficiency(bandwidth=1.0, compute=1.0, step_overhead_s=0.0)
    t = step_time(m, g, BF16, "bf16", 1, 0, 0, 8192, 4096, eff=eff)
    assert t == pytest.approx(step_flops(m, 0, 0, 8192, 4096) / 989.5e12)
    assert step_flops(m, 0, 0, 8192, 0) == pytest.approx(2 * m.n_params * 8192)


def test_fp8_compute_only_on_gpus_with_fp8_tensor_cores():
    assert get_gpu("H100").flops_per_s(True) == 2 * get_gpu("H100").flops_per_s(False)
    assert get_gpu("A100").flops_per_s(True) == get_gpu("A100").flops_per_s(False)


def test_moe_reads_fewer_weights_at_small_batch():
    q = get_model("qwen3-30b-a3b")
    one = weight_bytes_read(q, BF16, 1)
    many = weight_bytes_read(q, BF16, 4096)
    assert one < 0.35 * many
    assert many == pytest.approx(weights_bytes(q, BF16) - 2 * 151936 * 2048, rel=1e-3)


def test_tensor_parallel_adds_sync_time():
    m, g = get_model("llama-3.1-70b"), get_gpu("H100")
    eff = Efficiency()
    t2 = step_time(m, g, BF16, "bf16", 2, 1, 100, eff=eff)
    t4 = step_time(m, g, BF16, "bf16", 4, 1, 100, eff=eff)
    assert t4 < t2  # more bandwidth beats the extra sync at batch 1


def test_prefill_alone_chunks_sum():
    m, g = get_model("llama-3.1-8b"), get_gpu("H100")
    whole = prefill_time_alone(m, g, BF16, "bf16", 1, 4096, 8192)
    chunked = prefill_time_alone(m, g, BF16, "bf16", 1, 4096, 1024)
    assert chunked > whole  # each chunk pays the weight read and fixed step cost again


def test_bandwidth_utilization_definition():
    m, g = get_model("llama-3.1-8b"), get_gpu("H100")
    # Reading 16.06 GB in 10 ms on a 3.35 TB/s card is 47.9% utilization.
    assert bandwidth_utilization(m, g, BF16, "bf16", 1, 0, 0.010) == pytest.approx(
        16.06e9 / 0.010 / 3.35e12)
