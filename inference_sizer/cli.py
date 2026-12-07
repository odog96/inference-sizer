"""Command line: size a model and workload across GPU types.

Examples:
    inference-sizer --model llama-3.1-8b --qps 20 --input 1000 --output 300 \\
        --ttft-ms 500 --tpot-ms 50
    inference-sizer --model llama-3.1-70b --weights fp8 --gpus H100,H200 --qps 5 \\
        --input 4000 --output 500 --json
    inference-sizer --list
    inference-sizer --calibration
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .formulas import Efficiency, EngineConfig, kv_bytes_per_token, weights_bytes
from .gpus import GPUS, get_gpu
from .models import MODELS, WEIGHT_FORMATS, ModelSpec, get_model
from .serving import Workload, compare_gpus


def build_model(args) -> ModelSpec:
    if args.config:
        if not args.params:
            raise SystemExit("--config needs --params (billions; config.json has no count)")
        return ModelSpec.from_hf_config(args.config, args.params * 1e9,
                                        n_active_params=(args.active_params * 1e9
                                                         if args.active_params else None))
    if args.model:
        return get_model(args.model)
    needed = ("params", "layers", "hidden", "heads", "kv_heads")
    missing = [n for n in needed if getattr(args, n) is None]
    if missing:
        raise SystemExit("Give --model, --config, or all of: --params --layers --hidden "
                         "--heads --kv-heads (missing: " + ", ".join(missing) + ")")
    head_dim = args.head_dim or args.hidden // args.heads
    return ModelSpec(
        name=f"custom-{args.params:g}B", n_params=args.params * 1e9, n_layers=args.layers,
        hidden_size=args.hidden, n_heads=args.heads, n_kv_heads=args.kv_heads,
        head_dim=head_dim, vocab_size=args.vocab, mlp_width_active=args.mlp or 4 * args.hidden,
        n_active_params=args.active_params * 1e9 if args.active_params else None,
        source="command line")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="inference-sizer",
        description="Estimate GPU memory, throughput, latency, GPU count and cost per "
                    "million tokens for serving an LLM.")
    m = p.add_argument_group("model")
    m.add_argument("--model", help=f"preset: {', '.join(MODELS)}")
    m.add_argument("--config", help="path to a Hugging Face config.json (needs --params)")
    m.add_argument("--params", type=float, help="total parameters, billions")
    m.add_argument("--active-params", type=float, help="active parameters per token, billions (MoE)")
    m.add_argument("--layers", type=int)
    m.add_argument("--hidden", type=int)
    m.add_argument("--heads", type=int)
    m.add_argument("--kv-heads", type=int)
    m.add_argument("--head-dim", type=int)
    m.add_argument("--vocab", type=int, default=128256)
    m.add_argument("--mlp", type=int, help="feed-forward width (default 4 x hidden)")
    m.add_argument("--weights", default="bf16", choices=list(WEIGHT_FORMATS),
                   help="weight format (quantization)")
    m.add_argument("--kv-cache", default="bf16", choices=["bf16", "fp16", "fp8"],
                   help="KV cache element format")

    w = p.add_argument_group("workload")
    w.add_argument("--qps", type=float, default=1.0, help="requests per second")
    w.add_argument("--input", type=int, default=1000, help="average prompt tokens")
    w.add_argument("--output", type=int, default=250, help="average generated tokens")
    w.add_argument("--ttft-ms", type=float, help="target average time to first token, ms")
    w.add_argument("--tpot-ms", type=float, help="target average time per output token, ms")

    g = p.add_argument_group("hardware and engine")
    g.add_argument("--gpus", default=",".join(GPUS), help="comma-separated GPU types")
    g.add_argument("--price", action="append", default=[], metavar="GPU=USD_PER_HOUR",
                   help="override a GPU-hour price, e.g. --price H100=2.5 (repeatable)")
    g.add_argument("--headroom", type=float, default=0.8,
                   help="run replicas at this share of estimated capacity (default 0.8)")
    g.add_argument("--mem-util", type=float, default=0.9, help="vLLM gpu_memory_utilization")
    g.add_argument("--max-num-seqs", type=int, default=256)
    g.add_argument("--max-batched-tokens", type=int, default=8192)

    o = p.add_argument_group("output")
    o.add_argument("--json", action="store_true", help="print JSON")
    o.add_argument("--list", action="store_true", help="list presets and exit")
    o.add_argument("--calibration", action="store_true",
                   help="print the benchmark comparison summary and exit")
    return p


def _table(rows: List[dict], cols: List[str]) -> str:
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    line = "  ".join(c.ljust(w) for c, w in zip(cols, widths))
    out = [line, "  ".join("-" * w for w in widths)]
    for r in rows:
        out.append("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(cols, widths)))
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    args = parser().parse_args(argv)
    if args.list:
        print("Models:")
        for k, m in MODELS.items():
            moe = f", {m.active_params / 1e9:.1f}B active" if m.is_moe else ""
            print(f"  {k:16s} {m.n_params / 1e9:7.1f}B{moe}")
        print("GPUs:")
        for g in GPUS.values():
            print(f"  {g.name:10s} {g.memory_gib:4.0f} GB  {g.memory_bandwidth_gbs:5.0f} GB/s  "
                  f"BF16 {g.bf16_tflops:6.1f} TFLOPS  ${g.price_per_hour:.2f}/h")
        print("Weight formats:", ", ".join(WEIGHT_FORMATS))
        return 0
    if args.calibration:
        from .calibration import comparison_rows, summary_stats
        for k, s in summary_stats(comparison_rows(Efficiency())).items():
            print(f"{k}: n={s['n']}, median |error| {s['median_abs_error_pct']:.0f}%, "
                  f"mean signed {s['mean_signed_error_pct']:+.0f}%, "
                  f"within 25%: {s['within_25pct'] * 100:.0f}%")
        print("Full table: docs/calibration.md")
        return 0

    model = build_model(args)
    fmt = WEIGHT_FORMATS[args.weights]
    prices = {}
    for item in args.price:
        name, _, val = item.partition("=")
        prices[get_gpu(name).name] = float(val)
    gpus = []
    for name in args.gpus.split(","):
        g = get_gpu(name)
        gpus.append(g.with_price(prices[g.name]) if g.name in prices else g)

    wl = Workload(args.qps, args.input, args.output,
                  args.ttft_ms / 1e3 if args.ttft_ms else None,
                  args.tpot_ms / 1e3 if args.tpot_ms else None)
    engine = EngineConfig(args.mem_util, args.max_num_seqs, args.max_batched_tokens)
    ok, fail = compare_gpus(model, gpus, fmt, args.kv_cache, wl, engine, Efficiency(),
                            args.headroom)

    header = {
        "model": model.name, "weights": fmt.name, "kv_cache": args.kv_cache,
        "weights_GB": round(weights_bytes(model, fmt) / 1e9, 2),
        "kv_cache_KB_per_token": round(kv_bytes_per_token(model, args.kv_cache) / 1e3, 1),
        "workload": {"qps": wl.qps, "input_tokens": wl.input_tokens,
                     "output_tokens": wl.output_tokens, "ttft_target_ms": args.ttft_ms,
                     "tpot_target_ms": args.tpot_ms},
    }
    if args.json:
        print(json.dumps({**header, "options": [r.summary() for r in ok],
                          "does_not_work_on": fail}, indent=2))
        return 0 if ok else 1

    print(f"{model.name}, {fmt.name} weights ({header['weights_GB']} GB), "
          f"{args.kv_cache} KV cache ({header['kv_cache_KB_per_token']} KB per token)")
    print(f"Workload: {wl.qps:g} requests/s, {wl.input_tokens} tokens in, "
          f"{wl.output_tokens} out; targets: time to first token "
          f"{f'{args.ttft_ms:g} ms' if args.ttft_ms else 'none'}, time per output token "
          f"{f'{args.tpot_ms:g} ms' if args.tpot_ms else 'none'}\n")
    if ok:
        rows = []
        for r in ok:
            s = r.summary()
            rows.append({
                "GPU": s["gpu"], "GPUs": s["gpus"],
                "split": f"{s['replicas']} x {s['tensor_parallel']}",
                "$/hour": f"{s['cost_per_hour_usd']:.2f}",
                "$/1M tok": f"{s['usd_per_1M_tokens']:.3f}",
                "$/1M at full use": f"{s['usd_per_1M_tokens_at_full_capacity']:.3f}",
                "TTFT ms": s["ttft_ms_at_load"], "TPOT ms": s["tpot_ms_at_load"],
                "KV GB/GPU": s["kv_cache_per_gpu_GB"],
                "max req/s per copy": s["replica_max_qps"],
            })
        print(_table(rows, list(rows[0])))
        print("\nsplit = copies of the model x GPUs per copy. $/1M tok counts input + output "
              "tokens at the requested load; 'at full use' is the floor if every copy ran at "
              "its estimated capacity. TTFT and TPOT are averages at the requested load.")
    if fail:
        print(f"\nDoes not meet the targets (or does not fit) on: {', '.join(fail)}")
    print("\nEstimates, not measurements. Calibration and known gaps: docs/calibration.md")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
