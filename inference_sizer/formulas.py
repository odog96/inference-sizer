"""The sizing formulas. One function per quantity, each with its source.

Sources are cited by short key; full references are in docs/sources.md:

[PagedAttention] Kwon et al., "Efficient Memory Management for Large Language Model
    Serving with PagedAttention", SOSP 2023, arXiv:2309.06180.
[vLLM-mem]  vLLM engine arguments, ``--gpu-memory-utilization`` (default 0.9: "the
    fraction of GPU memory to be used for the model executor") and the worker's memory
    profiling step, which gives the KV cache whatever is left after weights, the profiled
    activation peak and non-PyTorch memory.
    https://docs.vllm.ai/en/latest/configuration/engine_args.html
[Kaplan]    Kaplan et al., "Scaling Laws for Neural Language Models", arXiv:2001.08361,
    Table 1: forward pass costs about 2N + 2 n_layer n_ctx d_attn operations per token.
[Pope]      Pope et al., "Efficiently Scaling Transformer Inference", MLSys 2023,
    arXiv:2211.05102: decoding small batches is limited by memory bandwidth (all weights
    and the KV cache are read every step); large batches and prefill are limited by
    compute.
[Roofline]  Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance
    Model", CACM 2009: run time >= max(bytes moved / bandwidth, operations / peak rate).
[MBU]       Databricks, "LLM Inference Performance Engineering: Best Practices" (2023):
    model bandwidth utilization = (weights + KV cache bytes) / time per output token /
    peak bandwidth; measured 55-60% at batch 1.
[Megatron]  Shoeybi et al., "Megatron-LM", arXiv:1909.08053: tensor parallelism needs two
    all-reduce operations per transformer layer in the forward pass.
[Article3]  Oliver Zarate's GPU sizing article 3 (inference) working code,
    predictions_inference.py: per-layer activation peak found with a CPU live-tensor
    snapshot; overhead allowances that are estimates awaiting GPU measurement.

Every constant that is not a published specification is marked ESTIMATE or MEASURED,
with where it came from. The efficiency factors (how close real kernels get to the
datasheet peak) are fitted against published benchmarks in calibration.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .gpus import GPU
from .models import KV_BYTES, ModelSpec, WeightFormat

GB = 1e9

# ---------------------------------------------------------------------------------
# Constants that are not specifications
# ---------------------------------------------------------------------------------

# MEASURED (H100, Oliver's Articles 1-2 sweeps): CUDA driver and kernel-library memory
# that PyTorch's allocator does not see. [Article3]
CUDA_CONTEXT_GB = 0.6
# ESTIMATE: memory held by vLLM's captured CUDA graphs outside the KV pool. [Article3]
CUDA_GRAPHS_GB = 1.0
# ESTIMATE: NCCL communication buffers per GPU when tensor parallelism > 1. [Article3]
TP_BUFFERS_GB = 0.5
# ESTIMATE: vLLM's sampler warm-up holds two fp32 vocabulary-wide rows per sequence
# during memory profiling. [Article3]
SAMPLER_FP32_COPIES = 2
# vLLM stores the KV cache in fixed blocks of 16 tokens by default. [PagedAttention]
KV_BLOCK_TOKENS = 16


@dataclass(frozen=True)
class EngineConfig:
    """Serving-engine settings that change the answer. Defaults follow vLLM; vLLM's own
    defaults for the two batch limits vary by version and GPU size, so set them to
    match your deployment."""
    gpu_memory_utilization: float = 0.90   # vLLM default [vLLM-mem]
    max_num_seqs: int = 256                # requests decoded together, at most
    max_num_batched_tokens: int = 8192     # tokens (prefill + decode) per engine step


@dataclass(frozen=True)
class Efficiency:
    """How close real kernels get to datasheet peaks, plus fixed per-step costs.

    Defaults are the values fitted on 2026-12-07 by calibration.py against the published
    benchmarks listed there (see docs/calibration.md); tests/test_calibration.py checks
    that refitting still gives them. Starting point before fitting: bandwidth 0.60 for
    every memory type [MBU], compute 0.50, step cost 2 ms, all-reduce 10 us.
    """
    bandwidth: float = 0.55        # share of peak memory bandwidth reached (HBM3/HBM3e: H100, H200)
    bandwidth_hbm2e: float = 0.775  # same, HBM2e (A100)
    bandwidth_gddr6: float = 0.875  # same, GDDR6 (A10, L4, L40S); fitted on L40S only
    compute: float = 0.375         # share of peak dense tensor FLOPS reached
    step_overhead_s: float = 0.002  # fixed cost per engine step (scheduling, launches, sampling)
    # Cost of splitting the model over NVLink GPUs, expressed as the time of each of the
    # two all-reduces per layer per step. The fitted value (145 us) is several times a
    # raw NCCL all-reduce of this size, so it also absorbs the other losses of tensor
    # parallelism (smaller matrix multiplies per GPU, imperfect overlap).
    tp_sync_nvlink_s: float = 145e-6
    # ESTIMATE, not fitted (no multi-GPU PCIe benchmark found): set equal to the fitted
    # NVLink value. PCIe Gen4 x16 moves 64 GB/s against NVLink's 600-900 GB/s, so real
    # splits over PCIe (A10, L4, L40S) are probably slower than estimated.
    tp_sync_pcie_s: float = 145e-6

    def bandwidth_for(self, gpu: GPU) -> float:
        """Different memory technologies reach different shares of their datasheet peak,
        so the share is fitted per memory type."""
        return {"HBM2e": self.bandwidth_hbm2e, "GDDR6": self.bandwidth_gddr6}.get(
            gpu.memory_type, self.bandwidth)


# ---------------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------------

def weights_bytes(model: ModelSpec, fmt: WeightFormat) -> float:
    """Bytes of weights in GPU memory: parameters x bytes per parameter. For quantized
    formats the input embedding and output projection usually stay at 16 bits (vLLM's
    GPTQ/AWQ/FP8 checkpoints leave lm_head unquantized), so those are counted at 2 bytes.
    [Article3: predict_weights_bytes]"""
    if not fmt.keeps_embeddings_16bit:
        return model.n_params * fmt.bytes_per_param
    emb = min(model.embedding_params, model.n_params)
    return (model.n_params - emb) * fmt.bytes_per_param + emb * 2.0


def kv_bytes_per_token(model: ModelSpec, kv_dtype: str = "bf16") -> float:
    """KV cache bytes per token: 2 (one key, one value) x layers x KV heads x head width
    x bytes per element. [PagedAttention, Sec. 2-3; e.g. OPT-13B: 2 x 40 x 5120 x 2 bytes
    = 800 KB per token]"""
    return 2.0 * model.n_layers * model.n_kv_heads * model.head_dim * KV_BYTES[kv_dtype]


def kv_bytes_per_token_per_gpu(model: ModelSpec, kv_dtype: str, tp: int) -> float:
    """With tensor parallelism each GPU holds its share of the KV heads; when there are
    more GPUs than KV heads, vLLM copies heads so each GPU still holds at least one."""
    heads = max(1, model.n_kv_heads // tp)
    return 2.0 * model.n_layers * heads * model.head_dim * KV_BYTES[kv_dtype]


def activation_bytes_per_gpu(model: ModelSpec, tokens_per_step: int, tp: int) -> float:
    """Temporary working memory of one engine step. Only one layer runs at a time, so
    the peak is one layer's working set for every token in the step: four hidden-width
    tensors plus three feed-forward-width tensors (gate, up, their product), at 2 bytes,
    with the feed-forward part split across tensor-parallel GPUs.
    [Article3: predict_activation_bytes, peak found by CPU live-tensor snapshot]"""
    per_token = 2.0 * (4 * model.hidden_size + 3 * model.mlp_width_active / tp)
    return tokens_per_step * per_token


def sampler_bytes_per_gpu(model: ModelSpec, max_num_seqs: int, tp: int) -> float:
    """ESTIMATE: fp32 logits and probabilities, vocabulary-wide, per sequence. [Article3]"""
    return max_num_seqs * model.vocab_size * 4.0 * SAMPLER_FP32_COPIES / tp


@dataclass
class MemoryPlan:
    tp: int
    budget_per_gpu: float
    weights_per_gpu: float
    activations_per_gpu: float
    sampler_per_gpu: float
    fixed_overhead_per_gpu: float
    kv_pool_per_gpu: float
    kv_bytes_per_token: float          # whole model
    kv_bytes_per_token_per_gpu: float
    kv_tokens: int                     # tokens of KV cache the replica can hold

    @property
    def fits(self) -> bool:
        return self.kv_tokens > 0

    def as_gb(self) -> dict:
        return {
            "budget_per_gpu_GB": self.budget_per_gpu / GB,
            "weights_per_gpu_GB": self.weights_per_gpu / GB,
            "activations_per_gpu_GB": self.activations_per_gpu / GB,
            "sampler_per_gpu_GB": self.sampler_per_gpu / GB,
            "fixed_overhead_per_gpu_GB": self.fixed_overhead_per_gpu / GB,
            "kv_pool_per_gpu_GB": self.kv_pool_per_gpu / GB,
            "kv_KB_per_token": self.kv_bytes_per_token / 1e3,
            "kv_tokens": self.kv_tokens,
        }


def memory_plan(model: ModelSpec, gpu: GPU, fmt: WeightFormat, kv_dtype: str, tp: int,
                engine: EngineConfig = EngineConfig()) -> MemoryPlan:
    """vLLM's sizing rule: take gpu_memory_utilization x the card, subtract weights, the
    activation peak of the largest step, the sampler warm-up and fixed overheads, and
    give the rest to the KV cache in 16-token blocks. Memory terms are per GPU; the token
    count is for the whole tensor-parallel group. [vLLM-mem, PagedAttention]"""
    budget = engine.gpu_memory_utilization * gpu.usable_memory_bytes
    w = weights_bytes(model, fmt) / tp
    act = activation_bytes_per_gpu(model, engine.max_num_batched_tokens, tp)
    samp = sampler_bytes_per_gpu(model, engine.max_num_seqs, tp)
    fixed = (CUDA_CONTEXT_GB + CUDA_GRAPHS_GB + (TP_BUFFERS_GB if tp > 1 else 0.0)) * GB
    pool = budget - w - act - samp - fixed
    per_tok_gpu = kv_bytes_per_token_per_gpu(model, kv_dtype, tp)
    if pool > 0:
        blocks = math.floor(pool / (per_tok_gpu * KV_BLOCK_TOKENS))
        tokens = blocks * KV_BLOCK_TOKENS
    else:
        tokens = 0
    return MemoryPlan(tp, budget, w, act, samp, fixed, pool,
                      kv_bytes_per_token(model, kv_dtype), per_tok_gpu, tokens)


# ---------------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------------

def weight_bytes_read(model: ModelSpec, fmt: WeightFormat, tokens_in_step: float) -> float:
    """Weight bytes one engine step reads from GPU memory.

    Dense model: every weight except the input embedding table (a lookup touches only a
    few rows). [Pope] Mixture-of-experts: the always-used weights plus the experts that at
    least one token in the step is routed to. With uniform routing of k of E experts per
    token, an expert is skipped by all T tokens with probability (1 - k/E)^T.
    ESTIMATE: uniform routing; real routers are uneven, so more experts stay idle at small
    batches than this assumes."""
    total = weights_bytes(model, fmt)
    emb_bytes = model.vocab_size * model.hidden_size * (
        2.0 if fmt.keeps_embeddings_16bit else fmt.bytes_per_param)
    if not model.is_moe:
        return total - emb_bytes
    dense, experts = model.expert_param_split()
    frac = model.experts_per_token / model.n_experts
    touched = 1.0 - (1.0 - frac) ** max(tokens_in_step, 0.0)
    bpp = total / model.n_params  # average bytes per parameter for this format
    return (dense * bpp - emb_bytes) + experts * bpp * touched


def step_flops(model: ModelSpec, decode_tokens: float, decode_context: float,
               prefill_tokens: float, prefill_context: float) -> float:
    """Arithmetic in one engine step: 2 operations per active parameter per token, plus
    attention over the context, 2 x layers x context x attention width per token.
    [Kaplan, Table 1] For prefill under a causal mask the average context is half the
    prompt, which the caller passes as prefill_context."""
    tokens = decode_tokens + prefill_tokens
    linear = 2.0 * model.active_params * tokens
    attn = 2.0 * model.n_layers * model.attention_width * (
        decode_tokens * decode_context + prefill_tokens * prefill_context)
    return linear + attn


def step_time(model: ModelSpec, gpu: GPU, fmt: WeightFormat, kv_dtype: str, tp: int,
              decode_tokens: float, decode_context: float,
              prefill_tokens: float = 0.0, prefill_context: float = 0.0,
              eff: Efficiency = Efficiency()) -> float:
    """Seconds for one engine step that decodes ``decode_tokens`` sequences (one new token
    each, average context ``decode_context``) and pushes ``prefill_tokens`` prompt tokens
    through (continuous batching with chunked prefill).

    Roofline: time = max(bytes read / effective bandwidth, operations / effective FLOPS)
    [Roofline, Pope], plus a fixed per-step cost, plus two all-reduces per layer when the
    model is split over GPUs [Megatron]. Bytes read = weights + the KV cache of every
    decoding sequence [MBU, Pope]."""
    bytes_read = (weight_bytes_read(model, fmt, decode_tokens + prefill_tokens)
                  + decode_tokens * decode_context * kv_bytes_per_token(model, kv_dtype))
    t_mem = bytes_read / (tp * gpu.bandwidth_bytes_per_s * eff.bandwidth_for(gpu))
    flops = step_flops(model, decode_tokens, decode_context, prefill_tokens, prefill_context)
    t_cmp = flops / (tp * gpu.flops_per_s(fmt.fp8_compute) * eff.compute)
    t_sync = 0.0
    if tp > 1:
        t_sync = 2 * model.n_layers * (eff.tp_sync_nvlink_s if gpu.nvlink else eff.tp_sync_pcie_s)
    return max(t_mem, t_cmp) + eff.step_overhead_s + t_sync


def prefill_time_alone(model: ModelSpec, gpu: GPU, fmt: WeightFormat, kv_dtype: str, tp: int,
                       prompt_tokens: int, chunk_tokens: int,
                       eff: Efficiency = Efficiency()) -> float:
    """Time to first token for one request on an otherwise idle replica: the prompt goes
    through in chunks of up to ``chunk_tokens``, each chunk attending to everything before
    it plus half of itself (causal mask)."""
    t, done = 0.0, 0
    while done < prompt_tokens:
        n = min(chunk_tokens, prompt_tokens - done)
        t += step_time(model, gpu, fmt, kv_dtype, tp, 0, 0, n, done + n / 2.0, eff)
        done += n
    return t


def bandwidth_utilization(model: ModelSpec, gpu: GPU, fmt: WeightFormat, kv_dtype: str,
                          tp: int, context: float, time_per_token: float) -> float:
    """Model bandwidth utilization at batch 1 as Databricks defines it: (weights + KV
    cache bytes) / time per output token / peak bandwidth of all GPUs. [MBU]"""
    bytes_ = weights_bytes(model, fmt) + context * kv_bytes_per_token(model, kv_dtype)
    return bytes_ / time_per_token / (tp * gpu.bandwidth_bytes_per_s)
