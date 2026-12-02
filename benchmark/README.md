# Benchmark suite

A benchmarking and testing suite that measures **latency, throughput, accuracy and reliability** across four system domains.

| Domain | Folder | Main tools | What it measures |
|---|---|---|---|
| Frontend | [`frontend/`](frontend/README.md) | Node, Playwright, optional Lighthouse | Core Web Vitals, rendering FPS under stress, in-browser API timing and error handling |
| Backend | [`backend/`](backend/README.md) | Python (stdlib), optional Locust / pytest | RPS, p50/p95/p99 latency, DB and connection-pool performance, rate limits, validation, memory leaks |
| Fine-tuned LLM | [`llm_finetune/`](llm_finetune/README.md) | Python, optional vLLM / Transformers | TTFT, inter-token latency, tokens/s, VRAM, accuracy delta vs. base, JSON/instruction/hallucination quality |
| Voice multi-agent | [`voice_multi_agent/`](voice_multi_agent/README.md) | Python, WebSockets | Voice-to-voice latency (< 800 ms target), WER, routing accuracy, barge-in recovery, noise and concurrency |

## Layout

```
benchmark/
├── README.md                     this file
├── .env.example                  shared configuration template
├── shared/
│   ├── logger.py                 result logger + metrics formatter (Python)
│   ├── logger.js                 same schema and CSV for the Node scripts
│   └── report_generator.py       aggregates every domain into one report
├── frontend/                     package.json, demo_site.js, test_core_web_vitals.js,
│                                 test_rendering_stress.js, test_api_client_latency.js
├── backend/                      requirements.txt, test_load_throughput.py,
│                                 test_db_query_perf.py, test_concurrency_limits.py
├── llm_finetune/                 requirements.txt, eval_dataset.jsonl, test_inference_speed.py,
│                                 test_task_accuracy.py, test_structured_output.py
├── voice_multi_agent/            requirements.txt, sample_audio/generate_samples.py,
│                                 test_voice_to_voice_latency.py, test_agent_handoff.py,
│                                 test_interruption_handling.py
└── results/                      JSON per run + all_results.csv + generated reports
```

Two files beyond the requested layout: `shared/logger.js` (the Node counterpart of `logger.py`, so all domains share one result format)
and `frontend/demo_site.js` (a built-in demo website used when no real URL is reachable).

## How it works

* **Self-contained.** Every script runs out of the box. If the target is not reachable it falls back to **mock mode** (a synthetic or built-in target) and says so. `--mock` forces it, `--live` refuses to fall back.
* **Same flags everywhere:** `--url`, `--concurrency`, `--iterations`, `--output`, `--mock`, `--live`, `--seed`, `--quiet`, `--env-file` (plus script-specific ones; run any script with `--help`).
* **Same output everywhere.** Each run prints a summary table and saves a JSON file in `results/` with `timestamp`, `domain`, `test_name`, `mode`, `p50_ms`, `p95_ms`, `p99_ms`, `throughput`, `status` (pass/fail), the individual `checks` with their thresholds, and domain-specific `metrics`. It also appends a row to `results/all_results.csv`.
* **Pass/fail checks** compare metrics to thresholds that you can override with flags. The exit code is `0` when everything passes and `1` otherwise, so the scripts work in CI.
* **Mock results are not real results.** They validate the tooling and graders and are labelled `"mode": "mock"` in the JSON and in the reports.

## Prerequisites

| You need | For |
|---|---|
| Python 3.9+ (developed on 3.13) | backend, LLM, voice, report generator |
| Node.js 18+ | frontend |
| Chromium via Playwright | real frontend measurements (`npx playwright install chromium`) |
| `websockets` | live voice tests |
| A model server (e.g. vLLM) or `torch` + `transformers` | live LLM tests |
| `ffmpeg`, `espeak-ng` (optional) | generating intelligible test audio |
| GPU with `nvidia-smi` (optional) | VRAM reporting |

Mock mode needs nothing beyond Python (and Node for the frontend scripts).

## Global quickstart

```bash
cd benchmark
cp .env.example .env                 # then set the URLs / models you want to test

# 1. Try every domain in mock mode (no servers, no GPU)
python backend/test_load_throughput.py --mock
python backend/test_db_query_perf.py --mock
python backend/test_concurrency_limits.py --mock
python llm_finetune/test_inference_speed.py --mock
python llm_finetune/test_task_accuracy.py --mock
python llm_finetune/test_structured_output.py --mock
python voice_multi_agent/test_voice_to_voice_latency.py --mock
python voice_multi_agent/test_agent_handoff.py --mock
python voice_multi_agent/test_interruption_handling.py --mock
(cd frontend && npm install && npx playwright install chromium && npm run mock)

# 2. Build the combined report
python shared/report_generator.py            # console table + results/report.md, report.html, report.json
```

Each domain has its own virtual environment instructions and full command list in its README. The short version for real runs:

```bash
# Backend
python backend/test_load_throughput.py --url http://localhost:8000 --concurrency 50 --iterations 5000

# Frontend
node frontend/test_core_web_vitals.js --url http://localhost:3000 --iterations 5

# LLM (OpenAI-compatible server, e.g. `vllm serve ./my-finetuned --served-model-name my-finetuned`)
python llm_finetune/test_task_accuracy.py --api-url http://localhost:8000/v1 --model my-finetuned --base-model base

# Voice
python voice_multi_agent/test_voice_to_voice_latency.py --url ws://localhost:8765/voice
```

## Configuration

Settings are read in this order, later wins: `.env` file, then real environment variables, then CLI flags. See `.env.example` for every variable:
`BACKEND_URL`, `DATABASE_URL`, `FRONTEND_URL`, `FRONTEND_API_URL`, `LLM_API_URL`, `LLM_API_KEY`, `FINETUNED_MODEL`, `BASE_MODEL`, `VOICE_WS_URL`, `VOICE_API_KEY`, `RESULTS_DIR` and a few more.

## Viewing the reports

```bash
python shared/report_generator.py                      # latest run of every test
python shared/report_generator.py --all                # every historical run
python shared/report_generator.py --domain backend     # one domain
python shared/report_generator.py --format md          # md, html and/or json
python shared/report_generator.py --results-dir /path/to/results
```

Open `results/report.html` in a browser, paste `results/report.md` into a PR, or load `results/all_results.csv` into a spreadsheet.
The report generator exits with `0` when everything passed, `2` when some test failed and `1` when there were no results.

## Running everything in CI

```bash
# Targets come from .env / environment (BACKEND_URL, LLM_API_URL, VOICE_WS_URL, FRONTEND_URL ...)
FAILED=0
for f in backend/test_*.py llm_finetune/test_*.py voice_multi_agent/test_*.py; do
  python "$f" --quiet || FAILED=1
done
(cd frontend && npm test) || FAILED=1
python shared/report_generator.py || true
exit $FAILED
```

Each domain uses a different target, so set them in `.env` rather than passing one `--url` to every script (the LLM scripts use `--api-url`).

## Interpreting results

* Compare **runs of the same setup** (same hardware, same data, same flags). Absolute numbers from a laptop do not transfer to production.
* Look at tail latency (p95/p99), not just means, and use a realistic `--concurrency`.
* The default thresholds are reasonable starting points, not standards. Set them from your SLOs.
* For the LLM accuracy and hallucination tests, replace the starter `eval_dataset.jsonl` and fake-entity questions with held-out data from your own task.
* The voice and frontend suites were developed against built-in demo targets and a scripted fake server; expect to adapt the voice WebSocket protocol (`LiveSession`) and the page selectors to your own stack.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "falling back to MOCK mode" | The target URL was not reachable. Start your server, check the URL, or pass `--mock` to silence the message. Use `--live` to make it an error. |
| Frontend numbers say "synthetic" | Playwright is not installed: `cd frontend && npm install && npx playwright install chromium` |
| Chromium fails to launch on Linux | `npx playwright install-deps chromium` |
| `Live mode needs the websockets package` | `pip install websockets` |
| WER is about 100 % in live voice tests | The fixtures are tone placeholders. Generate speech with `--engine espeak` or add real recordings. |
| No VRAM number | `nvidia-smi` is not on `PATH` (or use `--backend hf` on a CUDA machine). |
