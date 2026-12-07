"""Published benchmarks, the estimator's prediction for each, and the fit of the
efficiency factors.

Each benchmark row records exactly what the source reports, the source's URL and any
setting the source leaves out that the prediction had to assume (``assumed``).

Kinds of benchmark:

* ``offline_output_tps`` -- maximum output tokens per second with all requests queued at
  once (no latency target). Predicted as the replica's highest-throughput point with
  latency targets switched off.
* ``decode_tps``          -- output tokens per second for a fixed batch of requests, each
  streaming tokens. Predicted as batch / step time at that batch.
* ``ttft_alone``          -- time to first token for one request on an idle server.
* ``serving_tpot`` / ``serving_ttft`` -- average time per output token and time to first
  token while serving a stream of requests at the reported achieved request rate.

Fitting: the four efficiency factors are chosen to minimise the mean squared log error
over the rows marked ``fit=True``. Rows marked ``fit=False`` are a check the fit never
saw. Run ``python -m inference_sizer.calibration`` to refit and rewrite
docs/calibration.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from .formulas import Efficiency, EngineConfig, memory_plan, prefill_time_alone, step_time
from .gpus import get_gpu
from .models import WEIGHT_FORMATS, get_model
from .serving import Workload, operating_point_at_load, replica_capacity

TRT_0172 = "https://nvidia.github.io/TensorRT-LLM/0.18.2/performance/perf-overview.html"
TRT_LATEST = "https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html"
KOYEB = "https://www.koyeb.com/docs/hardware/gpu-benchmarks"
E2E = "https://docs.e2enetworks.com/docs/tir/benchmarks/inference_benchmarks/"
DATABRICKS = "https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices"

# TensorRT-LLM's benchmark gives the KV cache 95% of the memory left after weights
# ("--kv_cache_free_gpu_mem_fraction 0.95"); its batch limit for these runs is not
# published, so a high limit is assumed.
TRT_ENGINE = EngineConfig(gpu_memory_utilization=0.97, max_num_seqs=2048,
                          max_num_batched_tokens=8192)
VLLM_ENGINE = EngineConfig()


@dataclass
class Benchmark:
    kind: str
    model: str
    gpu: str
    tp: int
    weights: str
    kv: str
    input_tokens: int
    output_tokens: int
    published: float
    unit: str
    source: str
    engine_name: str
    batch: Optional[int] = None
    rate: Optional[float] = None
    fit: bool = True
    assumed: str = ""

    @property
    def label(self) -> str:
        extra = f", batch {self.batch}" if self.batch else ""
        extra += f", {self.rate:g} req/s" if self.rate else ""
        return (f"{self.model} {self.weights} on {self.tp}x {self.gpu}, "
                f"{self.input_tokens} in / {self.output_tokens} out{extra}")


def _trt(model, gpu, tp, i, o, value, src=TRT_0172):
    return Benchmark("offline_output_tps", model, gpu, tp, "fp8", "fp8", i, o, value,
                     "output tokens/s", src, "TensorRT-LLM (v0.17 data)",
                     assumed="FP8 KV cache; batch limit 2048; counted as output tokens/s "
                             "for the whole tensor-parallel group")


BENCHMARKS: List[Benchmark] = [
    # --- TensorRT-LLM perf overview, v0.18.2 docs (v0.17 data), FP8, max throughput ---
    _trt("llama-3.1-8b", "H100", 1, 128, 2048, 21109.38),
    _trt("llama-3.1-8b", "H100", 1, 1000, 1000, 15244.78),
    _trt("llama-3.1-8b", "H100", 1, 2048, 2048, 9488.42),
    _trt("llama-3.1-8b", "H100", 1, 5000, 500, 3559.36),
    _trt("llama-3.1-8b", "H100", 1, 2048, 128, 3556.73),
    _trt("llama-3.1-8b", "H200", 1, 128, 2048, 25398.86),
    _trt("llama-3.1-8b", "H200", 1, 1000, 1000, 17537.96),
    _trt("llama-3.1-8b", "H200", 1, 2048, 2048, 11968.5),
    _trt("llama-3.1-8b", "H200", 1, 5000, 500, 3987.79),
    _trt("llama-3.1-70b", "H100", 2, 128, 2048, 6169.58),
    _trt("llama-3.1-70b", "H100", 2, 1000, 1000, 4390.53),
    _trt("llama-3.1-70b", "H100", 2, 2048, 2048, 2898.16),
    _trt("llama-3.1-70b", "H100", 4, 128, 2048, 11511.93),
    _trt("llama-3.1-70b", "H100", 4, 1000, 1000, 7430.99),
    _trt("llama-3.1-70b", "H100", 4, 2048, 2048, 5480.03),
    _trt("llama-3.1-70b", "H200", 1, 128, 2048, 4165.68),
    _trt("llama-3.1-70b", "H200", 1, 1000, 1000, 2823.45),
    _trt("llama-3.1-70b", "H200", 2, 1000, 1000, 5164.76),
    _trt("llama-3.1-70b", "H200", 2, 2048, 2048, 4183.88),
    # Held out: same source family, newer release (v0.21 data, Llama 3.3 70B = same shapes).
    replace(_trt("llama-3.1-70b", "H100", 2, 1000, 1000, 4181.06, TRT_LATEST),
            engine_name="TensorRT-LLM (v0.21 data, Llama 3.3 70B)", fit=False),
    replace(_trt("llama-3.1-8b", "H200", 1, 500, 2000, 19759.16, TRT_LATEST),
            engine_name="TensorRT-LLM (v0.21 data)", fit=False),

    # --- Koyeb, vLLM benchmark CLI with random data, Llama 3.1 8B Instruct -----------
    *[Benchmark("decode_tps", "llama-3.1-8b", g, 1, "bf16", "bf16", 1024, 1024, v,
                "output tokens/s", KOYEB, "vLLM (version not stated)", batch=b,
                assumed="BF16 weights and KV cache (precision not stated); the "
                        "published t/s read as output tokens per second of decoding")
      for g, b, v in [("H100", 1, 99.0), ("A100-80GB", 1, 86.0), ("L40S", 1, 46.0),
                      ("H100", 8, 722.0), ("A100-80GB", 8, 632.0), ("L40S", 8, 330.0)]],

    # --- Databricks, Table 1: TTFT, 512-token prompt, batch 1, A100-40GB -------------
    *[Benchmark("ttft_alone", m, "A100-40GB", tp, "fp16", "fp16", 512, 1, v, "ms",
                DATABRICKS, "not stated (TensorRT-LLM used elsewhere in the post)",
                assumed="16-bit weights; prompt processed in one step")
      for m, tp, v in [("mpt-7b", 1, 46), ("mpt-7b", 2, 34), ("mpt-7b", 4, 26),
                       ("llama-2-70b", 4, 154), ("llama-2-70b", 8, 114)]],

    # --- E2E Networks, vLLM serving benchmark, Llama 3.1 8B, 1 GPU (check only) ------
    *[Benchmark(kind, "llama-3.1-8b", g, 1, "bf16", "bf16", i, o, v, "ms", E2E,
                "vLLM (version not stated)", rate=r, fit=False,
                assumed="BF16 (precision not stated); finite benchmark run treated as "
                        "steady state at the achieved request rate")
      for (g, i, o, r, ttft, tpot) in [
          ("H100", 128, 128, 35.04, 28.84, 22.27),
          ("H100", 2024, 128, 8.95, 200.06, 35.51),
          ("H100", 1024, 30, 19.03, 92.74, 22.07),
          ("H200", 128, 128, 37.32, 54.37, 16.09),
          ("H200", 2024, 128, 8.95, 204.51, 32.45),
          ("H200", 1024, 30, 19.03, 89.05, 19.20)]
      for kind, v in (("serving_tpot", tpot), ("serving_ttft", ttft))],
]


def predict(b: Benchmark, eff: Efficiency) -> Optional[float]:
    """The estimator's value for one benchmark row, in the row's unit."""
    model, gpu = get_model(b.model), get_gpu(b.gpu)
    fmt = WEIGHT_FORMATS[b.weights]
    if b.kind == "offline_output_tps":
        wl = Workload(qps=1, input_tokens=b.input_tokens, output_tokens=b.output_tokens)
        op = replica_capacity(model, gpu, fmt, b.kv, b.tp, wl, TRT_ENGINE, eff, ignore_slo=True)
        return op.output_tokens_per_s if op else None
    if b.kind == "decode_tps":
        ctx = b.input_tokens + b.output_tokens / 2.0
        return b.batch / step_time(model, gpu, fmt, b.kv, b.tp, b.batch, ctx, eff=eff)
    if b.kind == "ttft_alone":
        return 1e3 * prefill_time_alone(model, gpu, fmt, b.kv, b.tp, b.input_tokens,
                                        8192, eff)
    if b.kind in ("serving_tpot", "serving_ttft"):
        wl = Workload(qps=b.rate, input_tokens=b.input_tokens, output_tokens=b.output_tokens)
        op = operating_point_at_load(model, gpu, fmt, b.kv, b.tp, wl, b.rate, VLLM_ENGINE, eff)
        if op is None:
            return None
        return 1e3 * (op.tpot_s if b.kind == "serving_tpot" else op.ttft_s)
    raise ValueError(b.kind)


def log_errors(eff: Efficiency, rows: List[Benchmark]) -> List[float]:
    out = []
    for b in rows:
        p = predict(b, eff)
        out.append(5.0 if not p else math.log(p / b.published))
    return out


def loss(eff: Efficiency, rows: List[Benchmark]) -> float:
    e = log_errors(eff, rows)
    return sum(x * x for x in e) / len(e)


GRID = {
    "bandwidth": [round(0.40 + 0.025 * i, 3) for i in range(23)],        # 0.40 .. 0.95
    "bandwidth_hbm2e": [round(0.40 + 0.025 * i, 3) for i in range(23)],
    "bandwidth_gddr6": [round(0.40 + 0.025 * i, 3) for i in range(23)],
    "compute": [round(0.25 + 0.025 * i, 3) for i in range(27)],          # 0.25 .. 0.90
    "step_overhead_s": [i * 0.0005 for i in range(17)],                  # 0 .. 8 ms
    "tp_sync_nvlink_s": [i * 5e-6 for i in range(31)],                   # 0 .. 150 us
}
PRIOR = Efficiency(bandwidth=0.60, bandwidth_hbm2e=0.60, bandwidth_gddr6=0.60,
                   compute=0.50, step_overhead_s=0.002, tp_sync_nvlink_s=10e-6)


def fit(rows: Optional[List[Benchmark]] = None, start: Efficiency = PRIOR,
        rounds: int = 4) -> Tuple[Efficiency, float]:
    """Coordinate search: sweep one factor over its grid while holding the others,
    keep the best, repeat."""
    rows = rows if rows is not None else [b for b in BENCHMARKS if b.fit]
    best, best_loss = start, loss(start, rows)
    for _ in range(rounds):
        improved = False
        for name, values in GRID.items():
            for v in values:
                cand = replace(best, **{name: v})
                l = loss(cand, rows)
                if l < best_loss - 1e-12:
                    best, best_loss, improved = cand, l, True
        if not improved:
            break
    return best, best_loss


def comparison_rows(eff: Efficiency) -> List[Dict]:
    rows = []
    for b in BENCHMARKS:
        p = predict(b, eff)
        err = (p / b.published - 1) * 100 if p else None
        rows.append({"benchmark": b.label, "kind": b.kind, "engine": b.engine_name,
                     "unit": b.unit, "published": b.published, "estimate": p,
                     "error_pct": err, "used_in_fit": b.fit, "source": b.source,
                     "assumed": b.assumed})
    return rows


def _fmt(x):
    if x is None:
        return "n/a"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.1f}"


def summary_stats(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Error summary for the fitted rows, and for each group of held-out rows."""
    groups = {"used in the fit": [r for r in rows if r["used_in_fit"]],
              "held out, TensorRT-LLM newer release": [
                  r for r in rows if not r["used_in_fit"] and r["kind"] == "offline_output_tps"],
              "held out, vLLM serving under load (E2E Networks)": [
                  r for r in rows if not r["used_in_fit"] and r["kind"].startswith("serving")]}
    out = {}
    for name, sel in groups.items():
        errs = sorted(abs(r["error_pct"]) for r in sel if r["error_pct"] is not None)
        if not errs:
            continue
        signed = [r["error_pct"] for r in sel if r["error_pct"] is not None]
        out[name] = {"n": len(errs), "median_abs_error_pct": errs[len(errs) // 2],
                     "mean_signed_error_pct": sum(signed) / len(signed),
                     "within_25pct": sum(e <= 25 for e in errs) / len(errs),
                     "max_abs_error_pct": errs[-1]}
    return out


def render_markdown(eff: Efficiency, fit_loss: float) -> str:
    rows = comparison_rows(eff)
    stats = summary_stats(rows)
    lines = [
        "# Calibration: estimates compared with published benchmarks",
        "",
        "Generated by `python -m inference_sizer.calibration`. Do not edit by hand.",
        "",
        "## What was fitted",
        "",
        "Six factors that datasheets do not give were fitted to the rows marked "
        "\"yes\" in the \"Used in fit\" column, by minimising the mean squared log error:",
        "",
        f"- Share of peak memory bandwidth reached while decoding, by memory type "
        f"(starting point 0.60 for each, from Databricks' measured 55-60% at batch 1): "
        f"HBM3/HBM3e (H100, H200) **{eff.bandwidth:.3f}**, HBM2e (A100) "
        f"**{eff.bandwidth_hbm2e:.3f}**, GDDR6 (A10, L4, L40S; fitted on L40S rows only) "
        f"**{eff.bandwidth_gddr6:.3f}**",
        f"- Share of peak tensor-core speed reached on large batches and prompts: "
        f"**{eff.compute:.3f}** (starting point 0.50)",
        f"- Fixed time per engine step (scheduling, kernel launches, sampling): "
        f"**{eff.step_overhead_s * 1e3:.1f} ms**",
        f"- Cost of splitting the model across NVLink GPUs, as time per all-reduce (two "
        f"per layer per step): **{eff.tp_sync_nvlink_s * 1e6:.0f} microseconds**. This is "
        f"several times a raw all-reduce, so it also stands for the other losses of "
        f"splitting a model across GPUs.",
        "",
        f"Mean squared log error after the fit: {fit_loss:.4f}.",
        "",
        "## Headline",
        "",
    ]
    for k, s in stats.items():
        lines.append(f"- Rows {k} ({s['n']}): median size of error "
                     f"{s['median_abs_error_pct']:.0f}%, average signed error "
                     f"{s['mean_signed_error_pct']:+.0f}%, {s['within_25pct'] * 100:.0f}% of "
                     f"rows within 25%, worst {s['max_abs_error_pct']:.0f}%.")
    lines += [
        "",
        "Reading the held-out vLLM rows: under a steady stream of requests, the one "
        "published vLLM serving benchmark found reports time per output token and time "
        "to first token roughly twice what the estimator predicts. That source does not "
        "state the vLLM version or precision, and its runs were short, so part of the gap "
        "may be the source; but until a better check exists, treat latency-at-load "
        "estimates as optimistic and keep the planning headroom (default: run replicas at "
        "80% of their estimated capacity).",
    ]
    lines += [
        "",
        "Error = estimate / published - 1. For throughput rows (tokens/s), a positive "
        "error means the estimator is optimistic. For latency rows (ms), a negative error "
        "means the estimator is optimistic.",
        "",
        "## Table",
        "",
        "| Benchmark | Measure | Engine | Published | Estimate | Error | Used in fit |",
        "|---|---|---|---:|---:|---:|:---:|",
    ]
    for r in rows:
        err = f"{r['error_pct']:+.0f}%" if r["error_pct"] is not None else "n/a"
        lines.append(f"| {r['benchmark']} | {r['kind']} ({r['unit']}) | {r['engine']} | "
                     f"{_fmt(r['published'])} | {_fmt(r['estimate'])} | {err} | "
                     f"{'yes' if r['used_in_fit'] else 'no'} |")
    lines += ["", "## Sources and assumptions per source", ""]
    seen = set()
    for b in BENCHMARKS:
        key = (b.source, b.assumed)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {b.source} ({b.engine_name}). Settings assumed where the source "
                     f"is silent: {b.assumed or 'none'}.")
    lines += [
        "",
        "## Gaps",
        "",
        "- No published benchmark with enough detail was found for the A10 or the L4, so "
        "their estimates use the fitted factors without a direct check.",
        "- No multi-GPU benchmark over PCIe (A10, L4, L40S) was found, so the PCIe all-reduce "
        "time is an estimate, not fitted.",
        "- No mixture-of-experts benchmark is in the fit; MoE estimates assume tokens spread "
        "evenly across experts.",
        "- The TensorRT-LLM rows use FP8; the vLLM rows are assumed BF16 because the sources "
        "do not say. A different precision in the real runs would shift those errors.",
        "",
    ]
    return "\n".join(lines)


def main():
    import pathlib
    eff, l = fit()
    print("Fitted:", eff, "loss", round(l, 4))
    md = render_markdown(eff, l)
    out = pathlib.Path(__file__).resolve().parent.parent / "docs" / "calibration.md"
    out.write_text(md)
    print("Wrote", out)
    for k, s in summary_stats(comparison_rows(eff)).items():
        print(k, s)


if __name__ == "__main__":
    main()
