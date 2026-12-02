# Fine-tuned LLM benchmarks

Speed, accuracy and output-reliability benchmarks for a fine-tuned language model, compared against its base model.

| Script | What it tests |
|---|---|
| `test_inference_speed.py` | Time-to-First-Token (TTFT), Inter-Token Latency (ITL), decode throughput (tokens/s, per request and aggregate), end-to-end latency, peak GPU VRAM |
| `test_task_accuracy.py` | Fine-tuned vs. base on `eval_dataset.jsonl`: exact match, token F1, ROUGE-L, BLEU-4, optional LLM-as-a-judge; per-domain accuracy **delta** |
| `test_structured_output.py` | JSON validity, JSON-schema adherence, strict "JSON only" output, instruction following (8 verifiable constraints) and hallucination rate (fake-entity questions + grounded extraction) |

`eval_dataset.jsonl` is a 25-example starter set (`prompt`, `expected_output`, `domain_tag`) over six domains: support Q&A, SQL generation, JSON
extraction, classification, math and summarization. **Replace it with held-out examples from your own task**: the accuracy numbers are only as meaningful as the dataset.

## Backends

| `--backend` | What it talks to | Needs |
|---|---|---|
| `mock` | Deterministic synthetic model with virtual timing | nothing |
| `openai` | Any OpenAI-compatible streaming endpoint (vLLM, TGI, llama.cpp server, Ollama, hosted APIs) | a running server |
| `hf` | Hugging Face Transformers in-process | `torch`, `transformers` |
| `auto` (default) | `openai` if `--api-url` answers, otherwise `mock` | |

Mock mode needs no packages and no GPU. Its timings and accuracy come from a synthetic profile (fine-tuned about 90 % correct, base about 55 %),
so mock results validate the tooling and graders, **not your model**. They are labelled `"mode": "mock"`.

## Metrics tracked and what "good" looks like

| Metric | Default threshold | Flag |
|---|---|---|
| TTFT p95 | <= 500 ms | `--ttft-p95-ms` |
| ITL p95 | <= 50 ms | `--itl-p95-ms` |
| Decode speed (median per request) | >= 20 tok/s | `--min-decode-tps` |
| Peak VRAM | off by default | `--max-vram-mb` |
| Exact match (fine-tuned) | >= 0.50 | `--min-em` |
| ROUGE-L (fine-tuned) | >= 0.50 | `--min-rouge` |
| Accuracy delta vs. base (EM and ROUGE-L) | >= 0.00 | `--min-delta` |
| Valid-JSON rate | >= 95 % | `--min-parse-pct` |
| Schema adherence | >= 90 % | `--min-schema-pct` |
| Instruction following | >= 80 % | `--min-instr-pct` |
| Hallucination rate | <= 20 % | `--max-hallu-pct` |

Interactive chat usually wants TTFT well under 500 ms and ITL under about 30 ms (faster than reading speed). Treat all of these as starting points and set them from your product requirements.

Definitions: **TTFT** is request sent to first streamed token. **ITL** is the gap between consecutive tokens. **Decode tok/s** is tokens divided by decode time (excludes TTFT).
**Aggregate tok/s** is all output tokens divided by wall time, so it grows with `--concurrency` on a batching server such as vLLM.
**Hallucination rate** is the share of fake-entity questions answered confidently instead of abstaining, plus grounded-extraction cases where the model invented a value that was not in the text.

## Prerequisites and setup

```bash
cd benchmark/llm_finetune
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate

# Mock mode needs nothing. For real runs install what your backend needs:
pip install -r requirements.txt           # jsonschema, rouge-score, sacrebleu, torch, transformers, ...
```

**Serving your model for `--backend openai`** (Linux + NVIDIA GPU; do this in a separate terminal/environment):

```bash
pip install vllm
vllm serve ./checkpoints/my-finetuned --served-model-name my-finetuned --port 8000
# base model for the comparison, on another port or after swapping:
vllm serve meta-llama/Llama-3.1-8B-Instruct --served-model-name base --port 8001
```

LoRA adapters: serve with vLLM's `--enable-lora --lora-modules my-ft=./adapter` and use `--model my-ft` (base weights are shared).
`nvidia-smi` must be on `PATH` for VRAM reporting with `--backend openai`; `--backend hf` reads PyTorch's peak allocated memory instead.

## Configuration

Values come from `benchmark/.env` (copy `../.env.example`), the environment, or flags (flags win).

| Setting | Env var | Flag |
|---|---|---|
| Fine-tuned model endpoint (include `/v1`) | `LLM_API_URL` | `--api-url` |
| API key | `LLM_API_KEY` | `--api-key` |
| Fine-tuned model name / path | `FINETUNED_MODEL` | `--model` |
| Base model name / path | `BASE_MODEL` | `--base-model` |
| Separate server for the base model | `BASE_LLM_API_URL` | `--base-api-url` |
| Judge model (optional) | `JUDGE_API_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY` | `--judge-url`, `--judge-model`, `--judge-api-key` |
| Evaluation data | | `--dataset path.jsonl`, `--limit N` |
| Results folder | `RESULTS_DIR` | `--output` |

Other useful flags: `--concurrency`, `--iterations`, `--max-tokens`, `--temperature`, `--skip-base`, `--repeats` (structured output), `--warmup`.

## How to run

```bash
# Mock mode, no GPU or server
python test_inference_speed.py --mock
python test_task_accuracy.py --mock --judge
python test_structured_output.py --mock

# Real model behind an OpenAI-compatible server
python test_inference_speed.py   --api-url http://localhost:8000/v1 --model my-finetuned --concurrency 8 --iterations 64
python test_task_accuracy.py     --api-url http://localhost:8000/v1 --model my-finetuned --base-model base --base-api-url http://localhost:8001/v1
python test_structured_output.py --api-url http://localhost:8000/v1 --model my-finetuned --repeats 5 --temperature 0.7

# In-process Hugging Face model (single GPU)
python test_inference_speed.py --backend hf --model ./checkpoints/my-finetuned --iterations 20
python test_task_accuracy.py   --backend hf --model ./checkpoints/my-finetuned --base-model meta-llama/Llama-3.1-8B-Instruct

# With an LLM judge (1-5 rubric score added to the accuracy report)
python test_task_accuracy.py --api-url http://localhost:8000/v1 --judge --judge-url http://localhost:8002/v1 --judge-model judge

# The whole domain
for t in test_inference_speed test_task_accuracy test_structured_output; do python $t.py --api-url http://localhost:8000/v1; done

# Unit tests (metric implementations, JSON-schema validator, smoke tests)
pytest -q .
```

Notes:
* Speed tests warm the model up first (`--warmup`). Use a representative `--max-tokens` and `--concurrency`: speed depends heavily on batch size.
* With `--backend hf`, generations run one at a time on the single model instance, so `--concurrency` is ignored.
* Run the accuracy test at `--temperature 0` for reproducible numbers.
* Text metrics are implemented in pure Python. They are comparable to, but not byte-identical with, `rouge-score` / `sacrebleu`; use those libraries for published numbers.
* Metric trade-off: exact match is strict (good for classification, SQL, math); ROUGE-L / F1 suit free-form answers; use `--judge` for open-ended quality.

## Reading the results

Each script prints a summary and writes `benchmark/results/llm_finetune_<test>_<timestamp>.json` plus a row in `results/all_results.csv`. The accuracy JSON contains
per-domain scores for both models, the deltas, and the three worst fine-tuned examples.

```bash
python ../shared/report_generator.py --domain llm_finetune      # -> results/report.md, report.html, report.json
```

Exit code is `0` when all checks pass and `1` otherwise.
