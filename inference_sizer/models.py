"""Model architectures and weight formats.

A model is described by the handful of shape numbers that decide inference cost:

* total parameters (what must sit in GPU memory),
* active parameters per token (what each token's maths touches; smaller than the total
  for mixture-of-experts models, where each token is routed to a few "expert" feed-forward
  blocks out of many),
* layers, attention heads, key/value heads and head width (what sets the size of the
  KV cache -- the stored key and value vectors of every earlier token, kept so they are
  not recomputed for each new token),
* hidden width, active feed-forward width and vocabulary (temporary working memory).

Preset values are copied from each model's published Hugging Face ``config.json`` and
model card (URL in ``source``). They were written into this file from those published
configs, not downloaded during the build; ``ModelSpec.from_hf_config`` reads a real
``config.json`` so any preset can be checked or replaced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_params: float              # total parameters
    n_layers: int
    hidden_size: int
    n_heads: int                 # query heads
    n_kv_heads: int              # key/value heads (fewer than n_heads = grouped-query attention)
    head_dim: int
    vocab_size: int
    mlp_width_active: int        # feed-forward width one token passes through (top_k x expert width for MoE)
    n_active_params: Optional[float] = None   # None = dense model (active = total)
    n_experts: int = 0           # 0 = dense
    experts_per_token: int = 0
    source: str = ""

    @property
    def active_params(self) -> float:
        return self.n_active_params if self.n_active_params else self.n_params

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0 and self.experts_per_token > 0

    @property
    def attention_width(self) -> int:
        """Query heads x head width: the width of the attention output."""
        return self.n_heads * self.head_dim

    @property
    def embedding_params(self) -> float:
        """Input embedding plus output projection (counted twice unless tied); these
        usually stay at 16-bit when the rest of the model is quantized."""
        return 2.0 * self.vocab_size * self.hidden_size

    def expert_param_split(self):
        """(always-used parameters, total expert parameters) for an MoE model.

        Derived from the two published counts, assuming every expert has the same size:
        total = dense + experts, active = dense + experts x (k / E), so
        experts = (total - active) / (1 - k / E). Returns (n_params, 0) for dense models.
        """
        if not self.is_moe:
            return self.n_params, 0.0
        frac = self.experts_per_token / self.n_experts
        experts = (self.n_params - self.active_params) / (1.0 - frac)
        return self.n_params - experts, experts

    @classmethod
    def from_hf_config(cls, path: str, n_params: float, name: Optional[str] = None,
                       n_active_params: Optional[float] = None) -> "ModelSpec":
        """Build a spec from a Hugging Face config.json. Parameter counts are not in
        config.json, so pass them from the model card."""
        with open(path) as fh:
            cfg = json.load(fh)
        cfg = cfg.get("text_config", cfg)
        heads = cfg["num_attention_heads"]
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
        n_experts = cfg.get("num_local_experts") or cfg.get("num_experts") or 0
        k = cfg.get("num_experts_per_tok") or 0
        if n_experts and k:
            mlp = k * (cfg.get("moe_intermediate_size") or cfg["intermediate_size"])
        else:
            mlp = cfg["intermediate_size"]
        return cls(
            name=name or cfg.get("_name_or_path", path), n_params=n_params,
            n_layers=cfg["num_hidden_layers"], hidden_size=cfg["hidden_size"],
            n_heads=heads, n_kv_heads=cfg.get("num_key_value_heads", heads),
            head_dim=head_dim, vocab_size=cfg["vocab_size"], mlp_width_active=mlp,
            n_active_params=n_active_params, n_experts=n_experts, experts_per_token=k,
            source=path,
        )


_HF = "https://huggingface.co/"

MODELS: Dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        "Llama-3.1-8B", 8.03e9, 32, 4096, 32, 8, 128, 128256, 14336,
        source=_HF + "meta-llama/Llama-3.1-8B-Instruct (config.json; 8.03B parameters)"),
    "llama-3.1-70b": ModelSpec(
        "Llama-3.1-70B", 70.55e9, 80, 8192, 64, 8, 128, 128256, 28672,
        source=_HF + "meta-llama/Llama-3.1-70B-Instruct (config.json; 70.6B parameters). "
                     "Llama-3.3-70B has the same shapes."),
    "llama-3.1-405b": ModelSpec(
        "Llama-3.1-405B", 405.85e9, 126, 16384, 128, 8, 128, 128256, 53248,
        source=_HF + "meta-llama/Llama-3.1-405B-Instruct (config.json; 405.9B parameters)"),
    "mistral-7b": ModelSpec(
        "Mistral-7B-v0.3", 7.25e9, 32, 4096, 32, 8, 128, 32768, 14336,
        source=_HF + "mistralai/Mistral-7B-Instruct-v0.3 (config.json; 7.25B parameters)"),
    "mixtral-8x7b": ModelSpec(
        "Mixtral-8x7B", 46.7e9, 32, 4096, 32, 8, 128, 32000, 2 * 14336,
        n_active_params=12.9e9, n_experts=8, experts_per_token=2,
        source=_HF + "mistralai/Mixtral-8x7B-Instruct-v0.1 (config.json); 46.7B total / "
                     "12.9B active from the Mixtral paper, arXiv:2401.04088"),
    "qwen3-30b-a3b": ModelSpec(
        "Qwen3-30B-A3B", 30.5e9, 48, 2048, 32, 4, 128, 151936, 8 * 768,
        n_active_params=3.3e9, n_experts=128, experts_per_token=8,
        source=_HF + "Qwen/Qwen3-30B-A3B-Instruct-2507 (config.json; model card: 30.5B total, "
                     "3.3B activated)"),
    # Two older models, used only because published calibration numbers exist for them.
    "mpt-7b": ModelSpec(
        "MPT-7B", 6.7e9, 32, 4096, 32, 32, 128, 50432, 16384,
        source=_HF + "mosaicml/mpt-7b (config.json: d_model 4096, n_layers 32, n_heads 32, "
                     "expansion_ratio 4, vocab 50432; 6.7B parameters)"),
    "llama-2-70b": ModelSpec(
        "Llama-2-70B", 69.0e9, 80, 8192, 64, 8, 128, 32000, 28672,
        source=_HF + "meta-llama/Llama-2-70b-hf (config.json; 69B parameters)"),
}


def get_model(name: str) -> ModelSpec:
    key = name.strip().lower()
    if key in MODELS:
        return MODELS[key]
    for k, m in MODELS.items():
        if m.name.lower() == key:
            return m
    raise KeyError(f"Unknown model '{name}'. Known: {', '.join(MODELS)}")


# ----------------------------------------------------------------------------------
# Weight and KV-cache formats
# ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class WeightFormat:
    name: str
    bytes_per_param: float      # storage bytes per weight, including scale overhead
    fp8_compute: bool           # True when the matrix multiplies themselves run in FP8
    keeps_embeddings_16bit: bool
    source: str


WEIGHT_FORMATS: Dict[str, WeightFormat] = {
    "bf16": WeightFormat("bf16", 2.0, False, False,
                         "16-bit brain floating point: 2 bytes per parameter"),
    "fp16": WeightFormat("fp16", 2.0, False, False, "16-bit float: 2 bytes per parameter"),
    "fp8": WeightFormat(
        "fp8", 1.0, True, True,
        "8-bit float weights and activations (W8A8). 1 byte per weight; per-tensor or "
        "per-channel scales are negligible. Runs FP8 maths only on GPUs with FP8 tensor "
        "cores (L4, L40S, H100, H200); vLLM falls back to weight-only FP8 with 16-bit maths "
        "on A10/A100. See https://docs.vllm.ai/en/latest/features/quantization/fp8.html"),
    "int8": WeightFormat(
        "int8", 1.0, False, True,
        "8-bit integer weights, 16-bit maths (W8A16). 1 byte per weight."),
    "int4": WeightFormat(
        "int4", 0.5 + 4.0 / 128, False, True,
        "4-bit weights with one 16-bit scale and one 16-bit zero point per group of 128 "
        "weights (GPTQ, arXiv:2210.17323; AWQ, arXiv:2306.00978): 0.5 + 4/128 bytes per "
        "weight. 16-bit maths (W4A16)."),
}

KV_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1}
