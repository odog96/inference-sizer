# inference-sizer

Estimate what it takes to serve a large language model: GPU memory (weights and KV cache), throughput, latency, the number of GPUs, and cost per million tokens, for A10, L4, L40S, A100 (40 and 80 GB), H100 and H200.

Every formula cites its source ([docs/sources.md](docs/sources.md)), and the estimator is calibrated against published benchmarks with a comparison table ([docs/calibration.md](docs/calibration.md)). The results are estimates: measure on real hardware before buying.

## Install

```
python -m pip install -e ".[ui,dev]"
```

Python 3.9 or newer. The core estimator has no dependencies; the UI needs Streamlit and pandas, the tests need pytest.

## Command line

```
inference-sizer --model llama-3.1-70b --weights fp8 --kv-cache fp8 \
  --qps 5 --input 6000 --output 400 --ttft-ms 2000 --tpot-ms 50
```

- Model: a preset (`--list` shows them), a Hugging Face `config.json` (`--config path --params 8.0`), or the shape by hand (`--params --layers --hidden --heads --kv-heads ...`).
- Weight format: `--weights bf16|fp16|fp8|int8|int4`; KV cache format: `--kv-cache bf16|fp16|fp8`.
- Workload: requests per second, average prompt and answer tokens, optional targets for time to first token and time per output token.
- Hardware: `--gpus H100,H200` to limit the list; `--price H100=2.50` to use your own price per GPU-hour.
- `--json` for machine-readable output; `--calibration` prints the benchmark comparison.

## Streamlit app

```
streamlit run app/streamlit_app.py
```

Three tabs: sizing (the comparison table and a cost chart), calibration, and sources.

## Tests

```
python -m pytest
```

To regenerate the calibration table after changing a formula: `python -m inference_sizer.calibration`.

## Docs

- [docs/explainer.md](docs/explainer.md): how it works, in plain English
- [docs/scenarios.md](docs/scenarios.md): three worked customer scenarios (chatbot, RAG, batch summarization); rerun them with `./examples/scenarios.sh`
- [docs/cheat-sheet.md](docs/cheat-sheet.md): one-page summary for a blog post or LinkedIn series
- [docs/calibration.md](docs/calibration.md): estimates against published benchmarks
- [docs/sources.md](docs/sources.md): every source, and every constant labelled measured, fitted or estimate

## Layout

```
inference_sizer/gpus.py         GPU specifications and prices
inference_sizer/models.py       model shapes and weight formats
inference_sizer/formulas.py     memory and step-time formulas
inference_sizer/serving.py      batching, latency, GPU count and cost
inference_sizer/calibration.py  benchmarks, fitting and the comparison table
inference_sizer/cli.py          command line
app/streamlit_app.py            web UI
tests/                          pytest suite
```
