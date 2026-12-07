"""Streamlit front end for inference-sizer.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from inference_sizer.calibration import comparison_rows, summary_stats  # noqa: E402
from inference_sizer.formulas import (Efficiency, EngineConfig,  # noqa: E402
                                      kv_bytes_per_token, weights_bytes)
from inference_sizer.gpus import GPUS  # noqa: E402
from inference_sizer.models import MODELS, WEIGHT_FORMATS, ModelSpec  # noqa: E402
from inference_sizer.serving import Workload, compare_gpus  # noqa: E402

st.set_page_config(page_title="inference-sizer", layout="wide")
st.title("LLM inference sizer")
st.caption("Estimates GPU memory, throughput, latency, GPU count and cost per million "
           "tokens. Estimates, not measurements: see the Calibration tab for how close they "
           "come to published benchmarks.")

# ---------------- inputs ----------------
with st.sidebar:
    st.header("Model")
    choice = st.selectbox("Preset", list(MODELS) + ["custom"], index=0)
    if choice == "custom":
        params = st.number_input("Total parameters (billions)", 0.1, 2000.0, 8.0)
        active = st.number_input("Active parameters per token (billions; = total if dense)",
                                 0.1, 2000.0, params)
        layers = st.number_input("Layers", 1, 300, 32)
        hidden = st.number_input("Hidden width", 256, 65536, 4096, step=256)
        heads = st.number_input("Attention heads", 1, 512, 32)
        kv_heads = st.number_input("Key/value heads", 1, 512, 8)
        head_dim = st.number_input("Head width", 16, 512, hidden // heads)
        vocab = st.number_input("Vocabulary", 1000, 1_000_000, 128256)
        model = ModelSpec("custom", params * 1e9, int(layers), int(hidden), int(heads),
                          int(kv_heads), int(head_dim), int(vocab), int(4 * hidden),
                          n_active_params=active * 1e9 if active < params else None,
                          source="entered in the UI")
    else:
        model = MODELS[choice]
        st.caption(model.source)
    weights = st.selectbox("Weight format", list(WEIGHT_FORMATS), index=0)
    kv = st.selectbox("KV cache format", ["bf16", "fp8"], index=0)

    st.header("Workload")
    qps = st.number_input("Requests per second", 0.01, 100000.0, 10.0)
    inp = st.number_input("Average prompt tokens", 1, 1_000_000, 1000)
    out = st.number_input("Average output tokens", 1, 100_000, 250)
    use_ttft = st.checkbox("Time-to-first-token target", True)
    ttft = st.number_input("Target (ms)", 10.0, 600000.0, 1000.0, disabled=not use_ttft)
    use_tpot = st.checkbox("Time-per-output-token target", True)
    tpot = st.number_input("Target (ms) ", 1.0, 10000.0, 50.0, disabled=not use_tpot)

    st.header("GPUs and prices ($ per GPU-hour)")
    gpus = []
    for g in GPUS.values():
        c1, c2 = st.columns([1, 1])
        on = c1.checkbox(g.name, True, key="on" + g.name)
        price = c2.number_input("price", 0.0, 100.0, round(g.price_per_hour, 3),
                                key="p" + g.name, label_visibility="collapsed")
        if on:
            gpus.append(g.with_price(price) if abs(price - g.price_per_hour) > 1e-9 else g)
    st.caption("Default prices: AWS on-demand list price per GPU, us-east-1 (see the "
               "Sources tab). Type your own.")

    st.header("Engine")
    headroom = st.slider("Run each copy at this share of its capacity", 0.3, 1.0, 0.8, 0.05)
    mem_util = st.slider("GPU memory the engine may use (vLLM gpu_memory_utilization)",
                         0.5, 0.98, 0.9, 0.01)
    max_seqs = st.number_input("Max requests decoded together (max_num_seqs)", 1, 4096, 256)
    max_tok = st.number_input("Max tokens per engine step (max_num_batched_tokens)",
                              256, 65536, 8192)

wl = Workload(qps, int(inp), int(out), ttft / 1e3 if use_ttft else None,
              tpot / 1e3 if use_tpot else None)
engine = EngineConfig(mem_util, int(max_seqs), int(max_tok))
fmt = WEIGHT_FORMATS[weights]
ok, fail = compare_gpus(model, gpus, fmt, kv, wl, engine, Efficiency(), headroom)

tab1, tab2, tab3 = st.tabs(["Sizing", "Calibration", "Sources"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Weights", f"{weights_bytes(model, fmt) / 1e9:.1f} GB")
    c2.metric("KV cache per token", f"{kv_bytes_per_token(model, kv) / 1e3:.1f} KB")
    c3.metric("KV cache for one full request",
              f"{kv_bytes_per_token(model, kv) * (inp + out) / 1e9:.2f} GB")
    if ok:
        best = ok[0].summary()
        st.success(f"Cheapest: {best['gpus']} x {best['gpu']} "
                   f"({best['replicas']} copies of the model, {best['tensor_parallel']} GPU(s) "
                   f"each), ${best['cost_per_hour_usd']:.2f} per hour, "
                   f"${best['usd_per_1M_tokens']:.3f} per million tokens.")
        df = pd.DataFrame([r.summary() for r in ok])
        df = df.rename(columns={
            "gpu": "GPU", "tensor_parallel": "GPUs per copy", "replicas": "Copies",
            "gpus": "GPUs", "cost_per_hour_usd": "$/hour",
            "usd_per_1M_tokens": "$/1M tokens", "usd_per_1M_output_tokens": "$/1M output tokens",
            "usd_per_1M_tokens_at_full_capacity": "$/1M tokens at full use",
            "weights_per_gpu_GB": "Weights per GPU (GB)",
            "kv_cache_per_gpu_GB": "KV cache per GPU (GB)",
            "kv_cache_tokens_per_replica": "KV cache tokens per copy",
            "replica_max_qps": "Max req/s per copy",
            "replica_max_concurrency": "Max concurrent requests per copy",
            "ttft_ms_at_load": "Time to first token (ms)",
            "tpot_ms_at_load": "Time per output token (ms)",
            "concurrency_per_replica_at_load": "Concurrent requests per copy"})
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("GPU")["$/1M tokens"])
        st.caption("Latencies are averages at the requested load. '$/1M tokens' counts "
                   "prompt plus output tokens actually served; 'at full use' is the floor "
                   "if every copy ran at its estimated capacity.")
    else:
        st.error("No selected GPU meets the targets. Loosen the latency targets, quantize "
                 "the weights, or add larger GPUs.")
    if fail:
        st.warning("Does not fit or misses the targets on: " + ", ".join(fail))

with tab2:
    rows = comparison_rows(Efficiency())
    for k, s in summary_stats(rows).items():
        st.write(f"**Rows {k}** ({s['n']}): median size of error "
                 f"{s['median_abs_error_pct']:.0f}%, average signed error "
                 f"{s['mean_signed_error_pct']:+.0f}%, {s['within_25pct'] * 100:.0f}% within 25%.")
    st.dataframe(pd.DataFrame(rows)[["benchmark", "kind", "engine", "unit", "published",
                                     "estimate", "error_pct", "used_in_fit", "source"]],
                 hide_index=True, use_container_width=True)

with tab3:
    st.markdown(pathlib.Path(__file__).resolve().parent.parent.joinpath(
        "docs", "sources.md").read_text() if pathlib.Path(__file__).resolve().parent.parent
        .joinpath("docs", "sources.md").exists() else "docs/sources.md not found")
