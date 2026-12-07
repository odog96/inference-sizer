"""Serving model behaviour and the command line."""
import json

import pytest

from inference_sizer import cli
from inference_sizer.formulas import EngineConfig, Efficiency, memory_plan
from inference_sizer.gpus import GPUS, get_gpu
from inference_sizer.models import WEIGHT_FORMATS, get_model
from inference_sizer.serving import (Workload, operating_point, operating_point_at_load,
                                     replica_capacity, size_for_gpu)

BF16 = WEIGHT_FORMATS["bf16"]
M8 = get_model("llama-3.1-8b")
H100 = get_gpu("H100")


def _op(b, wl=Workload(1, 1000, 250)):
    plan = memory_plan(M8, H100, BF16, "bf16", 1)
    return operating_point(M8, H100, BF16, "bf16", 1, wl, b, plan)


def test_littles_law_holds():
    op = _op(32)
    # requests decoding = arrival rate x decoding time per request
    assert op.requests_per_s * 250 * op.step_time_s == pytest.approx(32)


def test_more_concurrency_more_throughput_and_more_latency():
    a, b = _op(8), _op(64)
    assert b.requests_per_s > a.requests_per_s
    assert b.tpot_s > a.tpot_s and b.ttft_s > a.ttft_s


def test_capacity_respects_latency_target():
    loose = replica_capacity(M8, H100, BF16, "bf16", 1, Workload(1, 1000, 250))
    tight = replica_capacity(M8, H100, BF16, "bf16", 1, Workload(1, 1000, 250, tpot_slo_s=0.015))
    assert tight.requests_per_s < loose.requests_per_s
    assert tight.tpot_s <= 0.015


def test_impossible_target_returns_none():
    assert replica_capacity(M8, H100, BF16, "bf16", 1,
                            Workload(1, 1000, 250, tpot_slo_s=0.001)) is None


def test_context_longer_than_kv_cache_is_rejected():
    # 8B in bf16 on an L4 leaves only a few GB for the KV cache.
    assert replica_capacity(M8, get_gpu("L4"), BF16, "bf16", 1,
                            Workload(1, 100_000, 1000)) is None


def test_fleet_scales_with_qps():
    r1 = size_for_gpu(M8, H100, BF16, "bf16", Workload(5, 1000, 250, 1.0, 0.05))
    r2 = size_for_gpu(M8, H100, BF16, "bf16", Workload(200, 1000, 250, 1.0, 0.05))
    assert r2.gpu_count > r1.gpu_count
    # The per-token cost falls as the fleet fills up, towards the full-use floor.
    assert r2.cost_per_million_tokens < r1.cost_per_million_tokens
    assert r2.cost_per_million_tokens >= r2.cost_per_million_tokens_at_capacity * 0.99


def test_cost_arithmetic():
    wl = Workload(10, 1000, 250)
    r = size_for_gpu(M8, H100, BF16, "bf16", wl)
    tokens_per_hour = 10 * 1250 * 3600
    assert r.cost_per_million_tokens == pytest.approx(r.cost_per_hour / tokens_per_hour * 1e6)
    assert r.cost_per_hour == pytest.approx(r.gpu_count * H100.price_per_hour)


def test_70b_needs_more_than_one_h100_in_bf16():
    r = size_for_gpu(get_model("llama-3.1-70b"), H100, BF16, "bf16", Workload(1, 1000, 250))
    assert r.tp >= 2


def test_load_point_meets_requested_rate():
    wl = Workload(10, 1000, 250)
    op = operating_point_at_load(M8, H100, BF16, "bf16", 1, wl, 10)
    assert op.requests_per_s >= 10
    assert op.concurrency == 1 or _op(op.concurrency - 1, wl).requests_per_s < 10


def test_cli_text(capsys):
    assert cli.main(["--model", "llama-3.1-8b", "--qps", "5", "--gpus", "H100,L40S"]) == 0
    out = capsys.readouterr().out
    assert "H100" in out and "L40S" in out and "$/1M tok" in out


def test_cli_json_and_price_override(capsys):
    cli.main(["--model", "mistral-7b", "--gpus", "H100", "--price", "H100=2", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["options"][0]["cost_per_hour_usd"] == pytest.approx(2 * data["options"][0]["gpus"])


def test_cli_custom_model(capsys):
    rc = cli.main(["--params", "8", "--layers", "32", "--hidden", "4096", "--heads", "32",
                   "--kv-heads", "8", "--gpus", "A100", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["options"][0]["gpu"] == "A100-80GB"


def test_cli_hf_config(tmp_path, capsys):
    cfg = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
           "num_key_value_heads": 8, "intermediate_size": 14336, "vocab_size": 128256}
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    assert cli.main(["--config", str(p), "--params", "8.03", "--gpus", "H100", "--json"]) == 0


def test_cli_list_and_calibration(capsys):
    assert cli.main(["--list"]) == 0
    assert cli.main(["--calibration"]) == 0
    assert "median" in capsys.readouterr().out
