# LLM inference sizing: the one-page cheat sheet

Four questions decide how many GPUs a language model needs to serve users. Each one has a back-of-envelope formula. Labels say where each number comes from: **Spec** (datasheet), **Quoted** (named published source), **Fitted** (tuned to match published benchmarks), **Estimate** (a reasoned allowance).

## 1. Do the weights fit?

> **weights (GB) = parameters (billions) × bytes per parameter**

16-bit = 2 bytes, 8-bit (FP8) = 1 byte, 4-bit ≈ 0.53 bytes (with per-group scales, Quoted: GPTQ, AWQ).
Llama 3.1 70B: 141 GB at 16-bit, 73 GB at FP8, 41 GB at 4-bit.
Whatever memory the weights leave is what serves users (next section), so a model that only just fits can serve almost no one.

## 2. How much memory does each conversation need?

> **KV cache per token = 2 × layers × KV heads × head width × bytes** (Quoted: the PagedAttention paper)

The KV cache (key-value cache) is the model's running memo of the conversation so far.
Llama 3.1 8B: 131 KB per token. Llama 3.1 70B: 328 KB per token (half that at FP8).
A 6,000-token prompt on the 70B model holds about 2 GB for one user.
vLLM uses 90% of the card by default (Quoted) and gives the KV cache whatever the weights and overheads leave.

## 3. How fast is one step?

Each step, the GPU reads every weight once and writes one token for every user in the batch.

> **step time ≈ max(bytes read ÷ usable bandwidth, operations ÷ usable compute) + about 2 ms**
> operations ≈ 2 × parameters × tokens in the step (Quoted: Kaplan et al. 2020)

Usable bandwidth is about 55% of the datasheet figure on H100/H200, 78% on A100, 88% on L40S; usable compute about 38% of peak (all Fitted, 2 ms too).
One user on Llama 3.1 8B on an H100: about 10 ms per token, 98 tokens/s (published: 99, Koyeb).
Eight users: about 11 ms per step, 726 tokens/s (published: 722). **Batching is nearly free until compute becomes the limit.**

## 4. How many GPUs?

> **GPUs = ceil(requests/s ÷ (one copy's capacity × 0.8)) × GPUs per copy**

A copy's capacity is the most requests per second it can take while still meeting your time-to-first-token and time-per-token targets and fitting its conversations in memory. The 0.8 is planning headroom (a choice, not a law).

> **$ per million tokens = $ per hour ÷ (tokens per hour ÷ 1,000,000)**

## What usually decides the answer

| Workload shape | What limits it | What helps |
|---|---|---|
| Short prompts, short answers (chat) | Memory bandwidth | Batching; FP8 weights; faster memory (H200) |
| Long prompts (RAG, documents) | Arithmetic speed | FP8 maths (L4, L40S, H100, H200; not A10 or A100); prefix caching |
| Big model on small GPUs | Memory capacity, then splitting cost | Bigger memory (H200), FP8, fewer GPUs per copy |
| Offline batch | Cost per token | Run near 100% of capacity; cheapest GPU per token, not per hour |

## Three examples (estimates, AWS list prices)

| Scenario | Cheapest option | $/1M tokens |
|---|---|---:|
| Chatbot: 8B, 20 req/s, 800 in / 250 out | 4 × A100 40GB (16-bit); 1 × H100 with FP8 | 0.145; 0.091 |
| RAG: 70B FP8, 5 req/s, 6,000 in / 400 out | 9 × H200 | 0.618 |
| Batch: 8B FP8, 500k docs in 8 h | 2 × H100, about $110 a night | 0.067 |

## How far to trust it

Matches 30 published throughput and latency figures with a median error of 11% (in-sample). Under a steady stream of requests, the one published vLLM benchmark shows latencies about **twice** the estimate, so keep headroom and measure before you buy.

Tool and sources: `inference-sizer` (CLI and Streamlit app); every formula and number is referenced in docs/sources.md.
