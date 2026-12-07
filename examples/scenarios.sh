#!/usr/bin/env bash
# Reproduce the three worked scenarios in docs/scenarios.md.
# Workload figures are example assumptions, not customer data.
set -euo pipefail

echo "== 1. Customer-support chatbot =="
inference-sizer --model llama-3.1-8b --qps 20 --input 800 --output 250 \
  --ttft-ms 500 --tpot-ms 40

echo; echo "== 1b. Same chatbot with FP8 weights and KV cache =="
inference-sizer --model llama-3.1-8b --weights fp8 --kv-cache fp8 --qps 20 \
  --input 800 --output 250 --ttft-ms 500 --tpot-ms 40 --gpus H100,L40S,A100-40GB,L4

echo; echo "== 2. RAG assistant over internal documents =="
inference-sizer --model llama-3.1-70b --weights fp8 --kv-cache fp8 --qps 5 \
  --input 6000 --output 400 --ttft-ms 2000 --tpot-ms 50

echo; echo "== 2b. Same RAG assistant with 16-bit weights =="
inference-sizer --model llama-3.1-70b --qps 5 --input 6000 --output 400 \
  --ttft-ms 2000 --tpot-ms 50 --gpus H200,H100

echo; echo "== 3. Overnight batch summarization: 500,000 documents in 8 hours =="
# 500,000 / (8 x 3600) = 17.4 requests per second. No latency targets.
inference-sizer --model llama-3.1-8b --weights fp8 --kv-cache fp8 --qps 17.4 \
  --input 3000 --output 300 --headroom 0.95

echo; echo "== 3b. Same batch job with Llama 3.1 70B =="
inference-sizer --model llama-3.1-70b --weights fp8 --kv-cache fp8 --qps 17.4 \
  --input 3000 --output 300 --headroom 0.95 --gpus H100,H200
