# Three worked customer scenarios

Each scenario is a typical request a customer brings, run through the estimator. The workloads (request rates, prompt and answer lengths, latency targets) are **example assumptions** chosen to be typical, not measurements from a real customer. Every result is an **estimate** from this tool (see [calibration.md](calibration.md) for how close it gets to published benchmarks). Prices are AWS on-demand list prices per GPU-hour, quoted with their dates in [sources.md](sources.md); a negotiated or on-premises price changes the ranking, so rerun with `--price GPU=USD`.

Run all three yourself with `./examples/scenarios.sh`.

Terms used below: **TTFT** (time to first token) is the wait before the answer starts; **TPOT** (time per output token) is the gap between later words; a **copy** (replica) is one complete running instance of the model, which may span several GPUs; **split** is copies × GPUs per copy; **KV cache** is the per-conversation memory the model keeps while it answers. [explainer.md](explainer.md) defines these in full.

---

## 1. Customer-support chatbot

**The ask.** "We want a support assistant on our website. Short questions, short answers, it has to feel snappy. Peak traffic is about 20 conversations' worth of messages a second."

**Assumptions.**

| Input | Value | Why |
|---|---|---|
| Model | Llama 3.1 8B, 16-bit weights | A small model is usually enough for scripted support |
| Requests per second | 20 | Example peak |
| Prompt | 800 tokens | System prompt plus a few turns of conversation |
| Answer | 250 tokens | A short paragraph |
| TTFT target | 500 ms | Feels immediate |
| TPOT target | 40 ms | About 25 tokens a second, faster than reading speed |

**Command.**

```
inference-sizer --model llama-3.1-8b --qps 20 --input 800 --output 250 --ttft-ms 500 --tpot-ms 40
```

**Result (estimate).**

| GPU | GPUs (split) | $/hour | $/1M tokens | TTFT | TPOT |
|---|---|---:|---:|---:|---:|
| A100 40GB | 4 (4 × 1) | 10.98 | 0.145 | 125 ms | 16.6 ms |
| A100 80GB | 4 (4 × 1) | 13.72 | 0.181 | 122 ms | 12.7 ms |
| H100 | 2 (2 × 1) | 13.76 | 0.182 | 45 ms | 12.2 ms |
| L40S | 4 (4 × 1) | 15.07 | 0.199 | 117 ms | 27.5 ms |
| H200 | 2 (2 × 1) | 15.82 | 0.209 | 43 ms | 8.7 ms |
| A10 | 10 (10 × 1) | 20.36 | 0.269 | 304 ms | 34.8 ms |
| L4 | 16 (4 × 4) | 26.70 | 0.353 | 103 ms | 30.0 ms |

**What it means.**

- Every GPU meets the targets; this is a question of cost, not feasibility. At list prices the A100 40GB is cheapest, and two H100s cost about the same as four A100 80GBs while starting each answer nearly three times sooner (45 ms against 122 ms).
- The 16-bit model takes 16 GB, which leaves the 24 GB L4 so little room for conversations that the tool splits each copy across four L4s. That is why the L4 comes last. The L4 split cost is itself uncalibrated (no published L4 or PCIe multi-GPU benchmark was found).
- **What-if: FP8.** Storing weights and the KV cache in 8 bits (`--weights fp8 --kv-cache fp8`) changes the picture: one H100 handles the whole load at $6.88/hour ($0.091 per million tokens), two L40S cost $7.53/hour, and the L4 no longer needs splitting (8 GPUs, $13.35/hour). The A100 gets no speed-up because it has no FP8 maths units. Check answer quality at 8 bits before relying on this.

---

## 2. RAG assistant over internal documents

RAG (retrieval-augmented generation) means the system first searches your documents and pastes the most relevant passages into the prompt, so the model answers from your content. Prompts get long; answers stay moderate.

**The ask.** "Our analysts ask questions over our internal reports. Quality matters, so we want a 70B model. A few seconds to start is fine."

**Assumptions.**

| Input | Value | Why |
|---|---|---|
| Model | Llama 3.1 70B, FP8 weights and KV cache | 70B for quality; FP8 to fit fewer GPUs |
| Requests per second | 5 | Example peak for a few hundred internal users |
| Prompt | 6,000 tokens | Question plus about ten retrieved passages |
| Answer | 400 tokens | A few paragraphs with citations |
| TTFT target | 2,000 ms | Users expect a short pause for a search |
| TPOT target | 50 ms | 20 tokens a second |

**Command.**

```
inference-sizer --model llama-3.1-70b --weights fp8 --kv-cache fp8 --qps 5 --input 6000 --output 400 --ttft-ms 2000 --tpot-ms 50
```

**Result (estimate).**

| GPU | GPUs (split) | $/hour | $/1M tokens | TTFT | TPOT |
|---|---|---:|---:|---:|---:|
| H200 | 9 (9 × 1) | 71.21 | 0.618 | 1,207 ms | 31.4 ms |
| H100 | 16 (4 × 4) | 110.08 | 0.956 | 354 ms | 41.7 ms |
| L40S | 48 (6 × 8) | 180.79 | 1.569 | 454 ms | 40.0 ms |
| A100 40GB | 112 (14 × 8) | 307.41 | 2.668 | 987 ms | 40.1 ms |
| A100 80GB | 112 (14 × 8) | 384.26 | 3.336 | 987 ms | 40.1 ms |
| A10, L4 | do not meet the targets | | | | |

**What it means.**

- Fifteen prompt tokens arrive for every answer token, so the GPUs spend most of their time reading prompts. That work is limited by arithmetic speed, not memory speed.
- The H100 and H200 have the same arithmetic speed (Spec). The H200 wins here because of its memory: the 72.7 GB of FP8 weights fit on one H200 with 58 GB left for conversations, so it needs no splitting. On the H100 the weights leave almost no room, so each copy spans four GPUs and pays the cost of the GPUs exchanging results twice per layer per step.
- Cost per million **output** tokens is $9.89 on the H200. Long-prompt workloads look cheap per total token and expensive per answer token; quote the one the customer's budget is written in.
- The A100s have no FP8 maths units, so they process the long prompts at 16-bit speed and need 112 GPUs.
- **What-if: 16-bit weights.** At 16 bits (141 GB of weights) the cheapest option becomes 32 H100s (4 copies × 8 GPUs) at $220/hour, about three times the FP8 H200 option.
- The biggest real-world lever is missing from this tool: **prefix caching** (reusing the KV cache when many prompts start with the same system prompt or passages) can cut prompt work sharply. Treat this result as the no-reuse case.

---

## 3. Overnight batch summarization

**The ask.** "Every night we summarize 500,000 documents. Nobody is waiting on any single one; it just has to finish in an 8-hour window, as cheaply as possible."

**Assumptions.**

| Input | Value | Why |
|---|---|---|
| Model | Llama 3.1 8B, FP8 weights and KV cache | Summaries rarely need a large model |
| Requests per second | 17.4 | 500,000 ÷ (8 × 3,600 s) |
| Prompt | 3,000 tokens | A few pages per document |
| Answer | 300 tokens | A summary paragraph |
| Latency targets | none | Offline job |
| Headroom | 0.95 | No traffic bursts to absorb; run GPUs close to full |

**Command.**

```
inference-sizer --model llama-3.1-8b --weights fp8 --kv-cache fp8 --qps 17.4 --input 3000 --output 300 --headroom 0.95
```

**Result (estimate).**

| GPU | GPUs | $/hour | $/1M tokens | Cost of the 8-hour job |
|---|---:|---:|---:|---:|
| H100 | 2 | 13.76 | 0.067 | about $110 |
| L40S | 4 | 15.07 | 0.073 | about $121 |
| H200 | 2 | 15.82 | 0.077 | about $127 |
| L4 | 12 | 20.03 | 0.097 | about $160 |
| A100 40GB | 9 | 24.70 | 0.119 | about $198 |
| A100 80GB | 9 | 30.88 | 0.149 | about $247 |
| A10 | 22 | 44.79 | 0.217 | about $358 |

(Job cost = $/hour × 8, Output. The job is about 1.65 billion tokens: 500,000 × 3,300.)

**What it means.**

- With no latency targets the tool packs each GPU with as many documents as its memory allows, which is where the newest GPUs pull ahead: the H100's FP8 arithmetic chews through long prompts fastest per dollar.
- The L40S comes close at list prices and is often easier to obtain; the difference is about $11 a night.
- **What-if: 70B model.** The same job on Llama 3.1 70B (FP8) needs 12 H200s or 14 H100s, about $95/hour, roughly $760 a night: about seven times the 8B cost. Worth it only if the 8B summaries are not good enough.
- Batch jobs are where the estimator is best calibrated: its throughput fit against NVIDIA's published maximum-throughput benchmarks has a median error of 11%. Latency figures matter less here.

---

## Caveats that apply to all three

- These are estimates. The one published benchmark of vLLM under a steady request stream reports latencies about twice the tool's estimates (see [calibration.md](calibration.md)). Keep the default 80% headroom for interactive workloads.
- A10 and L4 results, PCIe multi-GPU splits, and mixture-of-experts models are not calibrated against any benchmark.
- Prices are list prices for one cloud and region on the dates shown in [sources.md](sources.md).
- Measure the chosen configuration on real hardware before committing to it.
