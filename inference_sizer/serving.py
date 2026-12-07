"""From one engine step to a fleet: throughput, latency, GPU count and cost.

The serving model is continuous batching with chunked prefill, the way vLLM and
TensorRT-LLM run by default [Orca, Sarathi]:

* B requests are decoding at once; each engine step gives each of them one new token.
* New prompts are pushed through in the same steps, a chunk at a time, inside a per-step
  token budget (max_num_batched_tokens).

Steady state (Little's law: requests in the system = arrival rate x time in the system
[Little]): a request spends O steps decoding, so the replica completes
lambda = B / (O x step_time) requests per second. Over those O steps it also needed I
prompt tokens prefilled, so on average each step carries B x I / O prefill tokens.
That fixes the step's contents, the roofline gives its time, and everything else follows.

[Orca]   Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative
         Models", OSDI 2022 (continuous, iteration-level batching).
[Sarathi] Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with
         Sarathi-Serve", OSDI 2024, arXiv:2403.02369 (chunked prefill).
[Little] Little, "A Proof for the Queuing Formula L = lambda W", Operations Research 1961.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .formulas import (Efficiency, EngineConfig, MemoryPlan, memory_plan,
                       prefill_time_alone, step_time)
from .gpus import GPU
from .models import ModelSpec, WeightFormat

# Above this share of the per-step prefill budget, queues for prefill grow without
# bound in practice; treat as infeasible. ESTIMATE (planning choice).
MAX_PREFILL_LOAD = 0.9


@dataclass(frozen=True)
class Workload:
    qps: float                      # requests per second, whole service
    input_tokens: int               # average prompt length
    output_tokens: int              # average generated length
    ttft_slo_s: Optional[float] = None   # time-to-first-token target (average)
    tpot_slo_s: Optional[float] = None   # time-per-output-token target (average)


@dataclass
class OperatingPoint:
    concurrency: int                # requests decoding at once (B)
    step_time_s: float              # = average time per output token
    ttft_s: float
    requests_per_s: float
    output_tokens_per_s: float
    total_tokens_per_s: float
    prefill_load: float             # share of the per-step prefill budget in use
    memory_load: float              # share of the KV cache in use

    @property
    def tpot_s(self) -> float:
        return self.step_time_s


def operating_point(model: ModelSpec, gpu: GPU, fmt: WeightFormat, kv_dtype: str, tp: int,
                    wl: Workload, concurrency: int, plan: MemoryPlan,
                    engine: EngineConfig = EngineConfig(),
                    eff: Efficiency = Efficiency()) -> OperatingPoint:
    """Steady state of one replica with ``concurrency`` requests decoding."""
    B, I, O = concurrency, wl.input_tokens, max(wl.output_tokens, 1)
    ctx = I + O / 2.0                      # average context of a decoding request
    prefill_per_step = B * I / O           # Little's law, see module docstring
    t = step_time(model, gpu, fmt, kv_dtype, tp, B, ctx, prefill_per_step, I / 2.0, eff)
    lam = B / (O * t)

    budget = max(engine.max_num_batched_tokens - B, 1)
    load = prefill_per_step / budget
    # A new prompt needs ceil(I / budget) steps that each carry a full chunk, plus on
    # average half a step of waiting for the current step to end. Sharing the prefill
    # budget with other arriving prompts stretches this by 1 / (1 - load), the mean-wait
    # growth of a single-server queue. ESTIMATE: queueing shape not calibrated.
    chunk = min(I, budget)
    t_chunk = step_time(model, gpu, fmt, kv_dtype, tp, B, ctx, chunk, I / 2.0, eff)
    n_chunks = math.ceil(I / budget) if I > 0 else 0
    ttft = (n_chunks * t_chunk + 0.5 * t) / max(1e-6, 1.0 - min(load, 0.999))

    mem = B * ctx / plan.kv_tokens if plan.kv_tokens else float("inf")
    return OperatingPoint(B, t, ttft, lam, B / t, lam * (I + wl.output_tokens), load, mem)


def _feasible(op: OperatingPoint, wl: Workload, ignore_slo: bool) -> bool:
    if op.memory_load > 1.0 or op.prefill_load > MAX_PREFILL_LOAD:
        return False
    if ignore_slo:
        return True
    if wl.tpot_slo_s is not None and op.tpot_s > wl.tpot_slo_s:
        return False
    if wl.ttft_slo_s is not None and op.ttft_s > wl.ttft_slo_s:
        return False
    return True


def max_concurrency_by_memory(plan: MemoryPlan, wl: Workload, engine: EngineConfig) -> int:
    """Requests that fit in the KV cache at their average context, capped by the
    engine's max_num_seqs. Average context is prompt + half the output, because in
    steady state requests are spread evenly over their decoding progress and vLLM's
    paged allocation grows each request's cache as it goes. [PagedAttention]"""
    ctx = wl.input_tokens + wl.output_tokens / 2.0
    return int(min(engine.max_num_seqs, plan.kv_tokens // max(ctx, 1)))


def replica_capacity(model, gpu, fmt, kv_dtype, tp, wl: Workload,
                     engine: EngineConfig = EngineConfig(), eff: Efficiency = Efficiency(),
                     ignore_slo: bool = False, plan: Optional[MemoryPlan] = None
                     ) -> Optional[OperatingPoint]:
    """Highest-throughput operating point of one replica that meets memory, prefill and
    latency limits. None if no concurrency works (the model does not fit, a single
    request misses the latency target, or one request's context exceeds the KV cache)."""
    plan = plan or memory_plan(model, gpu, fmt, kv_dtype, tp, engine)
    if not plan.fits or plan.kv_tokens < wl.input_tokens + wl.output_tokens:
        return None
    b_max = max_concurrency_by_memory(plan, wl, engine)
    if b_max < 1:
        return None

    def op_at(b):
        return operating_point(model, gpu, fmt, kv_dtype, tp, wl, b, plan, engine, eff)

    # Latency, memory use and prefill load all rise with concurrency, so the feasible
    # concurrencies are 1..b* and binary search finds b*. Throughput rises with
    # concurrency, so b* is also the highest-throughput point.
    if not _feasible(op_at(1), wl, ignore_slo):
        return None
    lo, hi = 1, b_max
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _feasible(op_at(mid), wl, ignore_slo):
            lo = mid
        else:
            hi = mid - 1
    return op_at(lo)


def operating_point_at_load(model, gpu, fmt, kv_dtype, tp, wl: Workload, qps_per_replica: float,
                            engine: EngineConfig = EngineConfig(),
                            eff: Efficiency = Efficiency(),
                            plan: Optional[MemoryPlan] = None) -> Optional[OperatingPoint]:
    """Smallest concurrency whose throughput reaches ``qps_per_replica``: what one replica
    looks like when it carries that share of the traffic."""
    plan = plan or memory_plan(model, gpu, fmt, kv_dtype, tp, engine)
    if not plan.fits:
        return None
    b_max = max(1, max_concurrency_by_memory(plan, wl, engine))

    def op_at(b):
        return operating_point(model, gpu, fmt, kv_dtype, tp, wl, b, plan, engine, eff)

    if op_at(b_max).requests_per_s < qps_per_replica:
        return None
    lo, hi = 1, b_max          # throughput rises with concurrency: binary search
    while lo < hi:
        mid = (lo + hi) // 2
        if op_at(mid).requests_per_s >= qps_per_replica:
            hi = mid
        else:
            lo = mid + 1
    return op_at(lo)


@dataclass
class SizingResult:
    gpu: GPU
    tp: int
    replicas: int
    gpu_count: int
    cost_per_hour: float
    cost_per_million_tokens: float          # input + output tokens, at the requested load
    cost_per_million_output_tokens: float
    cost_per_million_tokens_at_capacity: float
    memory: MemoryPlan
    capacity: OperatingPoint                # best SLO-meeting point of one replica
    at_load: Optional[OperatingPoint]       # one replica at its share of the real load
    headroom: float

    def summary(self) -> dict:
        m = self.memory.as_gb()
        al = self.at_load or self.capacity
        return {
            "gpu": self.gpu.name, "tensor_parallel": self.tp, "replicas": self.replicas,
            "gpus": self.gpu_count, "cost_per_hour_usd": round(self.cost_per_hour, 2),
            "usd_per_1M_tokens": round(self.cost_per_million_tokens, 4),
            "usd_per_1M_output_tokens": round(self.cost_per_million_output_tokens, 4),
            "usd_per_1M_tokens_at_full_capacity": round(self.cost_per_million_tokens_at_capacity, 4),
            "weights_per_gpu_GB": round(m["weights_per_gpu_GB"], 2),
            "kv_cache_per_gpu_GB": round(m["kv_pool_per_gpu_GB"], 2),
            "kv_cache_tokens_per_replica": m["kv_tokens"],
            "replica_max_qps": round(self.capacity.requests_per_s, 3),
            "replica_max_concurrency": self.capacity.concurrency,
            "ttft_ms_at_load": round(al.ttft_s * 1e3, 1),
            "tpot_ms_at_load": round(al.tpot_s * 1e3, 2),
            "concurrency_per_replica_at_load": al.concurrency,
        }


def size_for_gpu(model: ModelSpec, gpu: GPU, fmt: WeightFormat, kv_dtype: str, wl: Workload,
                 engine: EngineConfig = EngineConfig(), eff: Efficiency = Efficiency(),
                 tp_options: Sequence[int] = (1, 2, 4, 8), headroom: float = 0.8,
                 ) -> Optional[SizingResult]:
    """Cheapest fleet of one GPU type that serves the workload within its targets.

    For each tensor-parallel size (the number of GPUs one copy of the model is split
    across) that divides the attention heads: find one replica's capacity, run replicas
    at ``headroom`` x that capacity (a planning margin for bursts, not a formula), and
    count GPUs. Pick the lowest cost, then the fewest GPUs."""
    best: Optional[SizingResult] = None
    tokens_per_req = wl.input_tokens + wl.output_tokens
    for tp in tp_options:
        if model.n_heads % tp:
            continue
        plan = memory_plan(model, gpu, fmt, kv_dtype, tp, engine)
        cap = replica_capacity(model, gpu, fmt, kv_dtype, tp, wl, engine, eff, plan=plan)
        if cap is None:
            continue
        replicas = max(1, math.ceil(wl.qps / (cap.requests_per_s * headroom)))
        n_gpu = replicas * tp
        cost = n_gpu * gpu.price_per_hour
        at_load = operating_point_at_load(model, gpu, fmt, kv_dtype, tp, wl,
                                          wl.qps / replicas, engine, eff, plan)
        tok_h = wl.qps * tokens_per_req * 3600
        out_h = wl.qps * wl.output_tokens * 3600
        cap_tok_h = cap.requests_per_s * tokens_per_req * 3600
        res = SizingResult(
            gpu, tp, replicas, n_gpu, cost,
            cost / tok_h * 1e6 if tok_h else float("inf"),
            cost / out_h * 1e6 if out_h else float("inf"),
            tp * gpu.price_per_hour / cap_tok_h * 1e6,
            plan, cap, at_load, headroom)
        if best is None or (res.cost_per_hour, res.gpu_count) < (best.cost_per_hour, best.gpu_count):
            best = res
    return best


def compare_gpus(model, gpus: List[GPU], fmt, kv_dtype, wl: Workload,
                 engine: EngineConfig = EngineConfig(), eff: Efficiency = Efficiency(),
                 headroom: float = 0.8):
    """Size the workload on each GPU type; returns (results that work, names that don't)."""
    ok, fail = [], []
    for g in gpus:
        r = size_for_gpu(model, g, fmt, kv_dtype, wl, engine, eff, headroom=headroom)
        (ok.append(r) if r else fail.append(g.name))
    ok.sort(key=lambda r: r.cost_per_hour)
    return ok, fail
