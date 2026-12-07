# PROGRESS

Running log of what is built, what is verified, and what is next.

## Status
First version complete (2026-12-07). 34 tests pass. Not yet pushed to GitHub (see "To publish").

## Done
- Package skeleton, pyproject, README.
- GPU catalogue (A10, L4, L40S, A100 40/80 GB, H100, H200) with datasheet source and AWS price source for every number.
- Model presets (Llama 3.1 8B/70B/405B, Mistral 7B, Mixtral 8x7B, Qwen3-30B-A3B, MPT-7B, Llama 2 70B), weight formats bf16/fp16/fp8/int8/int4, KV cache formats bf16/fp16/fp8. `--config` reads any Hugging Face config.json.
- Memory model following vLLM: 90% budget, weights, activation peak, sampler warm-up, fixed overheads, KV cache in 16-token blocks.
- Step-time model: roofline (memory time vs compute time) plus fixed step overhead and tensor-parallel exchange cost; FP8 maths only on GPUs that have it; mixture-of-experts expert reads.
- Serving model: continuous batching with chunked prefill, Little's law, TTFT with a queueing stretch, binary search for the largest batch meeting memory and latency targets, replicas with 80% headroom, cheapest tensor-parallel split per GPU, cost per million tokens (total, output only, and at full capacity).
- Calibration: 6 efficiency factors fitted to 30 published figures; 14 more held out. Table in docs/calibration.md.
- CLI (`inference-sizer`), Streamlit app (`app/streamlit_app.py`), 34 pytest tests including a headless app test.
- docs/: explainer, three scenarios (with examples/scenarios.sh), cheat sheet, sources, calibration.

## Verified
- KV cache formula reproduces the PagedAttention paper's 800 KB per token for OPT-13B (test).
- Calibration headline: median error 11% on the 30 fitted figures (in-sample), 23% on 2 newer TensorRT-LLM figures held out.
- The refit reproduces the shipped default factors (test).
- The scenario numbers in docs/scenarios.md and docs/cheat-sheet.md were copied from `./examples/scenarios.sh` output on 2026-12-07.

## Open questions and unverified items
- vLLM latency under a steady request stream: the one published source (E2E Networks, version and precision not stated) shows TTFT and TPOT about 2x the estimates. Not fixed; documented. A better source or our own measurement is needed.
- A10 and L4: no published benchmark found; uncalibrated. GDDR6 bandwidth share was fitted on L40S figures only.
- Tensor-parallel exchange cost over PCIe (A10, L4, L40S splits): set equal to the NVLink fitted value; an estimate.
- Mixture-of-experts: assumes tokens spread evenly over experts; no MoE benchmark in the fit.
- 4-bit and int8 weights: no benchmark in the fit.
- H100 and A100 40GB datasheet pages were not re-read during this build (figures match the widely published values).
- Model presets were written from the published Hugging Face configs, not downloaded during the build.
- Activation peak was measured on CPU (Article 3), not yet on GPU; CUDA graph memory, NCCL buffers and sampler warm-up are estimates.
- Prices are AWS on-demand list prices per GPU (8-GPU instance ÷ 8), page dates in docs/sources.md.
- The TTFT queueing stretch is a simple single-queue estimate, uncalibrated.

## To publish
GitHub repo creation from the build session was refused (403). To push:
1. Create an empty private repo `odog96/inference-sizer` on GitHub (no README).
2. `git clone /mnt/project-files/inference-sizer.bundle inference-sizer && cd inference-sizer`
3. `git remote set-url origin git@github.com:odog96/inference-sizer.git && git push -u origin main`

## Next (if continued)
1. Measure vLLM serving latency on one H100 (or find a better published source) and fit the queueing and step-overhead terms to it.
2. Add an A10 or L4 benchmark and a PCIe multi-GPU benchmark.
3. Add an MoE benchmark (Mixtral or Qwen3-30B-A3B).
4. Optional: prefix caching and speculative decoding.
