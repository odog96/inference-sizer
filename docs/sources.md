# Sources

Every formula and every number the estimator uses, with where it comes from. Three labels mark numbers that are not published specifications:

- **Measured**: measured by Oliver on real hardware (his GPU sizing article series).
- **Fitted**: chosen so the estimator matches published benchmarks (see [calibration.md](calibration.md)).
- **Estimate**: a reasoned allowance that has not been checked against a measurement yet.

## Papers and engine documentation behind the formulas

| What it supports | Source |
|---|---|
| KV cache size per token: 2 (key and value) × layers × key/value heads × head width × bytes. Worked example in the paper: OPT-13B needs 800 KB per token. Paged storage in 16-token blocks. | Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. https://arxiv.org/abs/2309.06180 |
| How vLLM splits GPU memory: it may use `gpu_memory_utilization` (default 0.9) of the card; weights, the measured activation peak and non-PyTorch memory come out first; the KV cache gets the rest. | vLLM engine arguments. https://docs.vllm.ai/en/latest/configuration/engine_args.html |
| FP8 weights: FP8 maths on GPUs with FP8 tensor cores, weight-only FP8 on older GPUs. | vLLM FP8 documentation. https://docs.vllm.ai/en/latest/features/quantization/fp8.html |
| Arithmetic per token: about 2 operations per parameter, plus 2 × layers × context × attention width for attention. | Kaplan et al., "Scaling Laws for Neural Language Models", 2020, Table 1. https://arxiv.org/abs/2001.08361 |
| Decoding small batches is limited by memory bandwidth (every weight and the KV cache are read each step); large batches and prompt processing are limited by compute. | Pope et al., "Efficiently Scaling Transformer Inference", MLSys 2023. https://arxiv.org/abs/2211.05102 |
| A step takes at least the longer of (bytes moved ÷ bandwidth) and (operations ÷ peak speed). | Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM, 2009. https://doi.org/10.1145/1498765.1498785 |
| Model bandwidth utilization: (weights + KV cache bytes) ÷ time per output token ÷ peak bandwidth; 55-60% measured at batch 1. Used as the starting point of the fit. | Databricks, "LLM Inference Performance Engineering: Best Practices", 2023. https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices |
| Splitting a model across GPUs (tensor parallelism) needs two all-reduce operations per layer per forward pass. | Shoeybi et al., "Megatron-LM", 2019. https://arxiv.org/abs/1909.08053 |
| Continuous batching: requests join and leave the running batch at every step. | Yu et al., "Orca", OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu |
| Chunked prefill: prompts are processed in chunks inside decode steps. | Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI 2024. https://arxiv.org/abs/2403.02369 |
| Requests in the system = arrival rate × time each spends in the system. | Little, "A Proof for the Queuing Formula: L = λW", Operations Research, 1961. https://doi.org/10.1287/opre.9.3.383 |
| 4-bit weights with a 16-bit scale and zero point per 128 weights. | GPTQ, https://arxiv.org/abs/2210.17323 ; AWQ, https://arxiv.org/abs/2306.00978 |
| Mixture-of-experts parameter counts (Mixtral: 46.7B total, 12.9B active). | Jiang et al., "Mixtral of Experts", 2024. https://arxiv.org/abs/2401.04088 |

## GPU specifications

Dense figures (no sparsity). NVIDIA's pages list some tensor-core speeds "with sparsity", which only applies to weights pruned to a fixed 2-of-4 pattern; those figures are halved here.

| GPU | Memory | Bandwidth | BF16 TFLOPS | FP8 TFLOPS | Link | Source |
|---|---|---|---|---|---|---|
| A10 | 24 GB GDDR6 | 600 GB/s | 125 | none | PCIe | https://www.nvidia.com/en-zz/data-center/products/a10-gpu/ |
| L4 | 24 GB GDDR6 | 300 GB/s | 121 | 242.5 | PCIe | https://www.nvidia.com/en-us/data-center/l4/ |
| L40S | 48 GB GDDR6 | 864 GB/s | 362 | 733 | PCIe | https://www.nvidia.com/en-eu/data-center/l40s.md |
| A100 40GB (SXM) | 40 GB HBM2e | 1,555 GB/s | 312 | none | NVLink | https://images.nvidia.com/data-center/a100/a100-datasheet.pdf (not re-read during this build) |
| A100 80GB (SXM) | 80 GB HBM2e | 2,039 GB/s | 312 | none | NVLink | https://www.nvidia.com/en-gb/data-center/a100.md |
| H100 (SXM) | 80 GB HBM3 | 3,350 GB/s | 989.5 | 1,979 | NVLink | https://www.nvidia.com/en-us/data-center/h100/ (not re-read during this build) |
| H200 (SXM) | 141 GB HBM3e | 4,800 GB/s | 989.5 | 1,979 | NVLink | https://www.nvidia.com/en-us/data-center/h200.md |

Usable memory: **Measured** 79.18 GiB of an H100's 80 GiB (Oliver's Articles 1-2), and **Estimate** that the same 99% share holds for the other GPUs.

## Prices (US$ per GPU-hour)

AWS on-demand Linux, us-east-1, for the 8-GPU instance divided by 8, read from the Holori AWS price calculator. List prices on the date the page shows; reserved, spot and on-premises costs are lower. Override them with `--price GPU=USD` or in the UI.

| GPU | Instance | Instance $/h | Per GPU | Page updated | Page |
|---|---|---|---|---|---|
| A10 (A10G) | g5.48xlarge | 16.288 | 2.04 | 2026-10-22 | https://calculator.holori.com/aws/ec2/g5.48xlarge |
| L4 | g6.48xlarge | 13.3504 | 1.67 | 2026-10-29 | https://calculator.holori.com/aws/ec2/g6.48xlarge |
| L40S | g6e.48xlarge | 30.1312 | 3.77 | 2026-10-15 | https://calculator.holori.com/aws/ec2/g6e.48xlarge |
| A100 40GB | p4d.24xlarge | 21.9576 | 2.74 | 2026-07-19 | https://calculator.holori.com/aws/ec2/p4d.24xlarge |
| A100 80GB | p4de.24xlarge | 27.447 | 3.43 | 2026-02-22 | https://calculator.holori.com/aws/ec2/p4de.24xlarge |
| H100 | p5.48xlarge | 55.04 | 6.88 | 2026-04-20 | https://calculator.holori.com/aws/ec2/p5.48xlarge |
| H200 | p5en.48xlarge | 63.296 | 7.91 | 2026-02-22 | https://calculator.holori.com/aws/ec2/p5en.48xlarge |

AWS's A10G has the A10's memory and bandwidth but lower tensor-core speed than the A10 datasheet figure used here.

## Model shapes

From each model's Hugging Face `config.json` and model card, written into `inference_sizer/models.py` from the published configs (not downloaded during the build). `ModelSpec.from_hf_config` and the CLI's `--config` read a real `config.json` to check or replace a preset. Links are in `models.py`.

## Constants that are not specifications

| Constant | Value | Label | Origin |
|---|---|---|---|
| Usable share of GPU memory | 0.99 | Measured (H100 only) | Oliver's Articles 1-2 |
| CUDA context memory | 0.6 GB | Measured (H100) | Oliver's Articles 1-2 |
| CUDA graph memory | 1.0 GB | Estimate | Oliver's Article 3 code |
| Tensor-parallel communication buffers | 0.5 GB per GPU | Estimate | Oliver's Article 3 code |
| Sampler warm-up | 2 fp32 vocabulary rows per sequence | Estimate | Oliver's Article 3 code |
| Activation peak per token | 2 bytes × (4 × hidden + 3 × feed-forward width ÷ GPUs per copy) | Measured on CPU, not GPU | Oliver's Article 3 CPU live-tensor snapshot |
| Share of peak bandwidth reached (HBM3, HBM2e, GDDR6) | 0.55, 0.775, 0.875 | Fitted | calibration.md |
| Share of peak compute reached | 0.375 | Fitted | calibration.md |
| Fixed time per engine step | 2 ms | Fitted | calibration.md |
| Cost of splitting across NVLink GPUs | 145 µs per all-reduce | Fitted | calibration.md |
| Same, across PCIe GPUs | 145 µs per all-reduce | Estimate (set equal to NVLink; no PCIe data) | — |
| Mixture-of-experts: experts read per step | 1 − (1 − k/E)^tokens of them | Estimate (assumes tokens spread evenly over experts) | — |
| Time-to-first-token queueing stretch | ÷ (1 − share of prompt budget in use) | Estimate (single-queue mean wait) | — |
| Planning headroom | run copies at 80% of capacity | Planning choice, not a formula | — |

## Benchmarks used for calibration

| Source | What it gives |
|---|---|
| TensorRT-LLM performance overview, v0.18.2 docs (v0.17 data). https://nvidia.github.io/TensorRT-LLM/0.18.2/performance/perf-overview.html | Maximum output tokens/s, FP8, Llama 3.1 8B and 70B on H100 and H200, 1-8 GPUs |
| TensorRT-LLM performance overview, latest docs (v0.21 data). https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html | Same, newer release; held out of the fit |
| Koyeb GPU benchmarks. https://www.koyeb.com/docs/hardware/gpu-benchmarks | vLLM, Llama 3.1 8B, fixed batches on H100, A100, L40S |
| Databricks (above), Table 1 | Time to first token, 512-token prompt, MPT-7B and Llama-2-70B on A100 40GB |
| E2E Networks inference benchmarks. https://docs.e2enetworks.com/docs/tir/benchmarks/inference_benchmarks/ | vLLM serving at fixed request rates, Llama 3.1 8B on H100 and H200; held out of the fit |
