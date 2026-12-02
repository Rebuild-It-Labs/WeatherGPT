# Backend benchmarks

Load, database and resilience benchmarks for a REST API.

| Script | What it tests |
|---|---|
| `test_load_throughput.py` | Requests per second, p50/p95/p99 latency, HTTP status breakdown and error rate under concurrent load |
| `test_db_query_perf.py` | Read/write query latency, connection-pool wait time and saturation (SQLite built in, PostgreSQL optional) |
| `test_concurrency_limits.py` | Rate limiting (429 + `Retry-After`), payload validation (14 malformed-input probes) and memory growth under sustained load |

All three run with the **Python standard library only**. If the target is not reachable they switch to **mock mode**
(an in-process mock API, or a temporary SQLite database), so you can try them immediately.

## Metrics tracked and what "good" looks like

These are the default pass thresholds. Every one can be changed with a flag.

| Metric | Default threshold | Flag |
|---|---|---|
| p99 latency | <= 500 ms | `--p99-ms` |
| Error rate (5xx + network errors) | <= 1 % | `--max-error-pct` |
| Throughput | >= 50 req/s | `--min-rps` |
| DB point-read p99 | <= 50 ms | `--read-p99-ms` |
| DB insert p99 | <= 100 ms | `--write-p99-ms` |
| Connection-pool wait p95 | <= 50 ms | `--pool-wait-p95-ms` |
| Rate limiting enforced | at least one `429`, with `Retry-After` | `--no-expect-rate-limit` to disable |
| Payload validation | 14 / 14 cases rejected with a 4xx, never a 5xx | |
| RSS growth under sustained load | <= 50 MB | `--max-rss-growth-mb` |

Thresholds are starting points, not universal truths: set them from your own SLOs.

## Prerequisites and setup

```bash
cd benchmark/backend
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# Optional extras (nothing is required for mock mode):
pip install -r requirements.txt        # locust, psutil, pytest, pytest-benchmark, psycopg
```

Python 3.9 or newer (developed and tested on 3.13).

## Configuration

Set values in `benchmark/.env` (copy `../.env.example`), as environment variables, or as CLI flags (flags win).

| Setting | Env var | Flag |
|---|---|---|
| API base URL | `BACKEND_URL` | `--url` |
| Database | `DATABASE_URL` | `--db-url` |
| Pool size | `DB_POOL_SIZE` | `--pool-size` |
| Server PID (memory sampling) | `SERVER_PID` | `--server-pid` |
| Results folder | `RESULTS_DIR` | `--output` |

Shared flags on every script: `--url`, `--concurrency`, `--iterations`, `--output`, `--mock`, `--live`, `--seed`, `--quiet`, `--env-file`.

### Pointing the tests at your API

The defaults assume a simple items API. Override the paths to match yours:

```bash
python test_load_throughput.py --url http://localhost:8000 \
    --list-path /v1/products --item-path "/v1/products/{id}" --post-path /v1/products --health-path /healthz
```

* `POST` bodies are `{"name": "<string>", "price": <number>}`. Edit `build_request()` in `test_load_throughput.py` if your API expects a different payload.
* `test_concurrency_limits.py` takes `--rate-path` (endpoint hammered for the rate-limit burst and the leak phase) and `--post-path` (endpoint used for the validation probes). The probes assume a `{name: string 1-100 chars, price: number >= 0}` schema; adjust `validation_cases()` for yours.
* Memory sampling needs the server's PID (`--server-pid`, ideally with `pip install psutil`). Without it the leak check is skipped and noted in the result.

## How to run

```bash
# Try everything in mock mode (no servers needed)
python test_load_throughput.py --mock
python test_db_query_perf.py --mock
python test_concurrency_limits.py --mock

# Real API
python test_load_throughput.py --url http://localhost:8000 --concurrency 50 --iterations 5000
python test_load_throughput.py --url http://localhost:8000 --concurrency 50 --duration 60    # time-boxed

# Real PostgreSQL (pip install "psycopg[binary]"). The tests create and drop their own uniquely named table.
python test_db_query_perf.py --db-url postgresql://bench:bench@localhost/bench --concurrency 32 --pool-size 16

# Rate limit / validation / leak test against a running server
python test_concurrency_limits.py --url http://localhost:8000 --server-pid $(pgrep -f uvicorn | head -1) --leak-duration 120

# The whole backend suite
for t in test_load_throughput test_db_query_perf test_concurrency_limits; do python $t.py --url http://localhost:8000; done

# pytest entry points and micro-benchmarks
pytest -q .
pytest test_db_query_perf.py --benchmark-only

# Locust web UI (distributed load, live charts) using the same traffic mix
locust -f test_load_throughput.py --host http://localhost:8000
```

Tip: set `--concurrency` above `--pool-size` in the DB test to watch pool wait time climb, and run the load test with
increasing `--concurrency` to find the knee where p99 starts to rise faster than throughput.

## Reading the results

Each run prints a summary table and writes `benchmark/results/backend_<test>_<timestamp>.json` (plus one row in
`results/all_results.csv`). Mock-mode results are labelled `"mode": "mock"`: they validate the tooling, not your system.

```bash
python ../shared/report_generator.py --domain backend      # -> results/report.md, report.html, report.json
```

Exit code is `0` when all checks pass and `1` otherwise, so the scripts work in CI.
