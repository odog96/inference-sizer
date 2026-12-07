# How inference-sizer works, in plain English

This page explains what the estimator does, step by step, without assuming you already know the jargon. Every term of art is defined the first time it appears. Every number says where it comes from:

- **Spec**: a published datasheet or model configuration figure.
- **Quoted**: taken from a named published source (listed in [sources.md](sources.md)).
- **Measured**: measured on real hardware in Oliver's GPU sizing article series.
- **Fitted**: chosen so the estimator matches published benchmarks ([calibration.md](calibration.md)).
- **Estimate**: a reasoned allowance not yet checked against a measurement.
- **Output**: produced by this tool, so it is itself an estimate.

## The question it answers

You want to serve a large language model (LLM) to users. You know three things:

1. **The model**: how many parameters (the learned numbers that make up the model) it has, how its layers are shaped, and how those parameters are stored (the "quantization", meaning how many bits each number takes: 16-bit, 8-bit or 4-bit).
2. **The workload**: how many requests arrive per second (QPS, queries per second), how long each prompt is and how long each answer is, measured in **tokens** (the word pieces a model reads and writes; one token is roughly three quarters of an English word), and how fast users need answers.
3. **The GPU options**: A10, L4, L40S, A100 (40 GB and 80 GB), H100, H200.

The tool tells you, for each GPU type: whether the model fits, how many GPUs you need, how fast answers come back, and what it costs per million tokens.

## Two speed targets

Users feel two delays, and the tool lets you set a target (an SLO, service level objective) for each:

- **Time to first token (TTFT)**: from sending the request to seeing the first word of the answer. Mostly the time to read the prompt.
- **Time per output token (TPOT)**: the gap between each later word. 40 ms per token is about 25 tokens a second, faster than most people read.

## Step 1: does it fit in memory?

A GPU's memory has to hold two big things.

**The weights.** Every parameter, stored at the chosen precision.

> weights = parameters × bytes per parameter

Llama 3.1 70B has about 70.6 billion parameters (Spec). At 16 bits (2 bytes) that is 141 GB (Output), more than one H100's 80 GB, so it must be split across GPUs. At 8 bits (FP8, an 8-bit floating-point format) it is 72.7 GB; at 4 bits about 40.6 GB (Output; 4-bit adds a small scale factor per group of 128 weights, Quoted from the GPTQ and AWQ papers).

**The KV cache.** When a model writes an answer, it keeps a running memo of every token so far, so it does not have to reread the whole conversation for every new word. That memo is the key-value cache (KV cache: for each token, each layer stores a "key" and a "value" vector). Its size per token is:

> KV cache per token = 2 (key and value) × layers × KV heads × head width × bytes

(Quoted: Kwon et al., the PagedAttention paper behind vLLM.) "KV heads" are the number of separate key/value streams per layer; newer models share them across query heads (grouped-query attention) to keep this number small. For Llama 3.1 8B: 2 × 32 × 8 × 128 × 2 bytes = 131 KB per token (Spec inputs, Output result). For Llama 3.1 70B it is 328 KB per token at 16 bits.

So a 6,000-token prompt on the 70B model needs about 2 GB of KV cache, just for one user. The KV cache, not the weights, is usually what limits how many users one GPU can serve at once.

**How vLLM divides memory.** vLLM (the most widely used open-source serving engine) does not use the whole card. By default it uses 90% (Quoted: vLLM's `gpu_memory_utilization` setting). From that budget it takes out the weights, a working-space peak for the calculations ("activations"), and fixed overheads, and gives the rest to the KV cache in blocks of 16 tokens. The tool copies that procedure. For Llama 3.1 8B at 16 bits on one H100 (Output):

| Item | GB | Where the number comes from |
|---|---:|---|
| Card memory the software can use | 85.0 | Measured: 79.18 GiB of 80 GiB on an H100 |
| vLLM's budget (90%) | 76.5 | Quoted default |
| Weights | 16.1 | Spec × 2 bytes |
| Activation peak | 1.0 | Measured on CPU in Article 3, not yet on GPU |
| Sampler warm-up | 0.3 | Estimate |
| CUDA context and CUDA graphs | 1.6 | 0.6 Measured, 1.0 Estimate |
| **Left for the KV cache** | **57.6** | Output: about 440,000 tokens |

## Step 2: how fast is one step?

LLMs write one token per user per **step**. In each step the GPU must:

1. **Read all the weights** from memory (and the KV cache of every active user).
2. **Do the arithmetic**: about 2 operations per parameter per token, plus attention work that grows with how long the conversation is (Quoted: Kaplan et al. 2020).

Each of these takes time, and the step takes as long as the slower of the two (the "roofline" model, Quoted: Williams, Waterman and Patterson 2009):

> step time = max(bytes read ÷ memory bandwidth, operations ÷ compute speed) + fixed overhead

- **Memory bandwidth** is how fast the GPU reads its own memory (an H100: 3,350 GB/s, Spec).
- **Compute speed** is how many operations per second its tensor cores (the matrix-maths units) can do (an H100: 989.5 trillion 16-bit operations per second, Spec).

No real program reaches the datasheet peak. The tool multiplies each peak by a share that real software reaches: about 55% of bandwidth on H100 and H200, 78% on A100, 88% on L40S, and 38% of compute (all Fitted). It also adds 2 ms per step for scheduling and launching work (Fitted).

**Why batching matters.** With one user, the GPU reads 16 GB of weights to produce one token: almost all the time goes to reading. With 64 users, it reads the same weights once and produces 64 tokens. That is why serving engines run many users together in a **batch**:

| Llama 3.1 8B, 16-bit, one H100 | Step time | Tokens per second | Published |
|---|---:|---:|---:|
| 1 user | 10.3 ms | 98 | 99 (Koyeb, vLLM) |
| 8 users | 11.0 ms | 726 | 722 (Koyeb, vLLM) |
| 64 users | 17.1 ms | 3,734 | no published figure found |

(Estimates are Output; the published column is Quoted.) Step time barely rises from 1 to 8 users, which is why batching is close to free until compute starts to be the limit.

**FP8.** Storing weights in 8 bits halves the bytes read. On GPUs with FP8 tensor cores (L4, L40S, H100, H200) it also doubles compute speed. On A10 and A100, which lack them, it only saves memory and reading time (Quoted: vLLM FP8 docs).

**Splitting a model across GPUs.** When a model doesn't fit on one GPU, or one GPU is too slow, the weights are split across several, each doing part of every layer. This is "tensor parallelism" (TP). The GPUs must exchange results twice per layer per step (Quoted: the Megatron-LM paper), which costs time. The tool charges 145 microseconds per exchange (Fitted on NVLink GPUs; the same figure is an Estimate for PCIe-connected GPUs, for which no benchmark was found). It tries splits of 1, 2, 4 and 8 GPUs and keeps whichever is cheapest for your workload.

**Mixture-of-experts models** (MoE, such as Mixtral or Qwen3-30B-A3B) use only some of their parameters per token. The tool counts only the active parameters for arithmetic, and estimates how many experts' weights a batch reads, assuming tokens spread evenly over experts (Estimate; no MoE benchmark was found to check it).

## Step 3: how many users can one copy serve?

The engine (vLLM, in the way the tool models it) keeps a running batch. Users join and leave at every step ("continuous batching", Quoted: the Orca paper), and long prompts are read in chunks mixed into the same steps as answer-writing ("chunked prefill", Quoted: Sarathi-Serve).

For a given number of users in the batch, the tool works out:

- the step time, including the prompt chunks being read alongside;
- the request rate that batch size supports, by **Little's law** (Quoted: Little 1961): users in the system = arrival rate × time each spends there;
- the TTFT, including a wait that grows as the prompt-reading capacity fills up (Estimate: a simple single-queue wait);
- whether the KV cache can hold that many users' conversations.

It then searches for the biggest batch that meets your TTFT and TPOT targets and fits in memory. That is one copy's capacity.

## Step 4: how many GPUs and what it costs

> copies needed = requests per second ÷ (one copy's capacity × 0.8)

The 0.8 is planning headroom (a choice, not a formula; change it with `--headroom`): run each copy at 80% of its estimated capacity, so a burst of traffic or an optimistic estimate does not break your targets.

> GPUs = copies × GPUs per copy
> cost per hour = GPUs × price per GPU-hour
> cost per million tokens = cost per hour ÷ (tokens per hour ÷ 1,000,000)

Prices default to AWS on-demand list prices (Quoted, with the date of each price in [sources.md](sources.md)). Your real price is probably lower; set it with `--price H100=2.50`. The tool shows three costs: per million tokens (input and output) at your load, per million output tokens, and the floor you would reach if every copy ran flat out.

## How good are the estimates?

[calibration.md](calibration.md) compares the estimator with 44 published benchmark figures:

- **30 figures used to fit the six efficiency factors** (TensorRT-LLM maximum throughput, vLLM fixed-batch decode speed, time to first token): median error 11%, 87% within 25%. These are in-sample, so they flatter the tool.
- **2 newer TensorRT-LLM figures held out of the fit**: 23% error.
- **12 vLLM figures under a steady stream of requests, held out of the fit**: the published latencies are about twice what the tool predicts. That source does not state its vLLM version or precision, so part of the gap may be the source. Until better data exists, read TTFT and TPOT at load as optimistic, and keep the headroom.

Not calibrated at all: A10 and L4 (no benchmark found), PCIe multi-GPU splits, mixture-of-experts models, and 4-bit weights.

## What it leaves out

- Speculative decoding, prefix caching (reusing the KV cache of a shared system prompt) and other engine features that can change the picture a lot.
- Bursty traffic: it plans for an average rate, with headroom.
- Long-context limits per request (it plans with average lengths, not the longest request).
- Networking, CPU, storage, and the cost of idle time outside the planned load.

These are ways the real deployment can differ. Measure on your own hardware before committing to a purchase.
