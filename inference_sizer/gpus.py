"""GPU catalogue: memory, memory bandwidth, tensor-core speed, interconnect and price.

Every number has its source next to it. Two kinds of source appear:

* SPEC  -- NVIDIA's own product page or datasheet (URL in ``spec_source``).
  NVIDIA lists tensor-core speeds "with sparsity" for some GPUs; sparsity only helps
  when half the weights are zero in a fixed 2-of-4 pattern, which ordinary LLM
  checkpoints are not, so every figure here is the dense (no-sparsity) figure, i.e.
  half the starred datasheet number where the datasheet only gives the sparse one.
* PRICE -- AWS on-demand Linux price in us-east-1 for the 8-GPU instance, divided by 8,
  as shown on the Holori AWS price calculator pages listed in ``price_source``. These
  are list prices on the date shown; reserved, spot and private-cloud costs are lower
  and should be typed in with ``--price`` or in the UI.

Units: memory in GiB (2**30 bytes, the unit NVIDIA's "80GB" really means), bandwidth in
GB/s (1e9 bytes per second, NVIDIA's unit), compute in TFLOPS (1e12 operations/s).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional

GIB = 2 ** 30

# Usable fraction of the card's memory after the driver and ECC take their share.
# MEASURED on an H100 80GB in Oliver's GPU sizing article series (Articles 1 and 2): the
# out-of-memory messages reported 79.18 GiB total capacity, i.e. 79.18 / 80 = 0.990.
# ASSUMED to carry over to the other GPUs (not measured on them).
USABLE_MEMORY_FRACTION = 79.18 / 80


@dataclass(frozen=True)
class GPU:
    name: str
    memory_gib: float            # SPEC
    memory_bandwidth_gbs: float  # SPEC, GB/s
    bf16_tflops: float           # SPEC, dense
    fp8_tflops: Optional[float]  # SPEC, dense; None = no FP8 tensor cores
    nvlink: bool                 # SPEC: NVLink between GPUs (else PCIe only)
    memory_type: str             # SPEC: GDDR6, HBM2e, HBM3 or HBM3e
    price_per_hour: float        # PRICE, US$ per GPU-hour
    spec_source: str
    price_source: str
    notes: str = ""

    @property
    def usable_memory_bytes(self) -> float:
        return self.memory_gib * GIB * USABLE_MEMORY_FRACTION

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self.memory_bandwidth_gbs * 1e9

    def flops_per_s(self, use_fp8: bool) -> float:
        """Peak dense tensor-core FLOPS for the compute format actually used."""
        if use_fp8 and self.fp8_tflops:
            return self.fp8_tflops * 1e12
        return self.bf16_tflops * 1e12

    def with_price(self, price_per_hour: float) -> "GPU":
        return replace(self, price_per_hour=price_per_hour,
                       price_source="user supplied")


_HOLORI = "https://calculator.holori.com/aws/ec2/"

GPUS: Dict[str, GPU] = {
    "A10": GPU(
        name="A10", memory_gib=24, memory_bandwidth_gbs=600, bf16_tflops=125,
        fp8_tflops=None, nvlink=False, memory_type="GDDR6",
        price_per_hour=16.288 / 8,
        spec_source="https://www.nvidia.com/en-zz/data-center/products/a10-gpu/ "
                    "(24 GB GDDR6, 600 GB/s, BF16 125 TFLOPS dense / 250 sparse, PCIe Gen4)",
        price_source=_HOLORI + "g5.48xlarge ($16.288/h for 8x A10G, page updated 2026-10-22)",
        notes="AWS sells the A10G, a variant of the A10 with the same 24 GB and 600 GB/s; "
              "its tensor-core speed is lower than the A10 datasheet figure used here.",
    ),
    "L4": GPU(
        name="L4", memory_gib=24, memory_bandwidth_gbs=300, bf16_tflops=121,
        fp8_tflops=242.5, nvlink=False, memory_type="GDDR6",
        price_per_hour=13.3504 / 8,
        spec_source="https://www.nvidia.com/en-us/data-center/l4/ (24 GB, 300 GB/s, "
                    "BF16 242 and FP8 485 TFLOPS listed with sparsity; page says dense is half)",
        price_source=_HOLORI + "g6.48xlarge ($13.3504/h for 8x L4, page updated 2026-10-29)",
    ),
    "L40S": GPU(
        name="L40S", memory_gib=48, memory_bandwidth_gbs=864, bf16_tflops=362.05,
        fp8_tflops=733, nvlink=False, memory_type="GDDR6",
        price_per_hour=30.1312 / 8,
        spec_source="https://www.nvidia.com/en-eu/data-center/l40s.md (48 GB GDDR6, 864 GB/s, "
                    "BF16 362.05 / 733 sparse, FP8 733 / 1,466 sparse, PCIe Gen4, no NVLink)",
        price_source=_HOLORI + "g6e.48xlarge ($30.1312/h for 8x L40S, page updated 2026-10-15)",
    ),
    "A100-40GB": GPU(
        name="A100-40GB", memory_gib=40, memory_bandwidth_gbs=1555, bf16_tflops=312,
        fp8_tflops=None, nvlink=True, memory_type="HBM2e",
        price_per_hour=21.9576 / 8,
        spec_source="https://images.nvidia.com/data-center/a100/a100-datasheet.pdf "
                    "(A100 40GB SXM: 1,555 GB/s; BF16 312 dense / 624 sparse). "
                    "Not re-read in this build: values from the original A100 datasheet.",
        price_source=_HOLORI + "p4d.24xlarge ($21.9576/h for 8x A100 40GB, page updated 2026-07-19)",
    ),
    "A100-80GB": GPU(
        name="A100-80GB", memory_gib=80, memory_bandwidth_gbs=2039, bf16_tflops=312,
        fp8_tflops=None, nvlink=True, memory_type="HBM2e",
        price_per_hour=27.447 / 8,
        spec_source="https://www.nvidia.com/en-gb/data-center/a100.md (80GB HBM2e SXM, "
                    "2,039 GB/s, BF16 624 TFLOPS with sparsity -> 312 dense, NVLink 600 GB/s)",
        price_source=_HOLORI + "p4de.24xlarge ($27.447/h for 8x A100 80GB, page updated 2026-02-22)",
    ),
    "H100": GPU(
        name="H100", memory_gib=80, memory_bandwidth_gbs=3350, bf16_tflops=989.5,
        fp8_tflops=1979, nvlink=True, memory_type="HBM3",
        price_per_hour=55.04 / 8,
        spec_source="https://www.nvidia.com/en-us/data-center/h100/ (H100 SXM: 80 GB, 3.35 TB/s, "
                    "BF16 1,979 and FP8 3,958 TFLOPS with sparsity, NVLink 900 GB/s). Not "
                    "re-read in this build; compute matches the H200 page, which was.",
        price_source=_HOLORI + "p5.48xlarge ($55.04/h for 8x H100, page updated 2026-04-20)",
    ),
    "H200": GPU(
        name="H200", memory_gib=141, memory_bandwidth_gbs=4800, bf16_tflops=989.5,
        fp8_tflops=1979, nvlink=True, memory_type="HBM3e",
        price_per_hour=63.296 / 8,
        spec_source="https://www.nvidia.com/en-us/data-center/h200.md (H200 SXM: 141 GB, 4.8 TB/s, "
                    "BF16 1,979 and FP8 3,958 TFLOPS with sparsity, NVLink 900 GB/s)",
        price_source=_HOLORI + "p5en.48xlarge ($63.296/h for 8x H200, page updated 2026-02-22)",
    ),
}

# Short aliases people type.
ALIASES = {"A100": "A100-80GB", "A10G": "A10", "L40": "L40S"}


def get_gpu(name: str) -> GPU:
    key = name.strip()
    for cand in (key, key.upper(), ALIASES.get(key.upper(), "")):
        if cand in GPUS:
            return GPUS[cand]
    raise KeyError(f"Unknown GPU '{name}'. Known: {', '.join(GPUS)}")
