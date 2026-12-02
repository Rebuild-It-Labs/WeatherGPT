# Frontend benchmarks

Real-browser benchmarks (Chromium driven by Playwright) for a web app.

| Script | What it tests |
|---|---|
| `test_core_web_vitals.js` | LCP, CLS, FCP, estimated TTI, plus TTFB, TBT, DOM node count and JS heap, over N cold page loads. Optional Lighthouse run. |
| `test_rendering_stress.js` | Large lists (10k rows), rapid state updates and scrolling: average FPS, frame-time p95/p99, dropped frames, long tasks, DOM nodes, heap growth |
| `test_api_client_latency.js` | In-browser `fetch` timing per endpoint (p50/p95/p99, TTFB, status breakdown) **and** error handling under 11 injected faults (HTTP errors, malformed JSON, aborts, timeouts, offline) |

Helper files: `demo_site.js` is a built-in demo website (storefront, stress harness and API-client page) used as a
fallback target; `../shared/logger.js` writes results in the same format as the Python scripts.

## Metrics tracked and what "good" looks like

| Metric | Default threshold | Flag |
|---|---|---|
| LCP (p75) | <= 2500 ms | `--lcp-ms` |
| CLS (p75) | <= 0.1 | `--cls` |
| FCP (p75) | <= 1800 ms | `--fcp-ms` |
| TTI (p75, estimated) | <= 3800 ms | `--tti-ms` |
| TBT (p75) | <= 200 ms | `--tbt-ms` |
| DOM nodes | <= 1500 | `--max-dom-nodes` |
| JS heap used | <= 100 MB | `--max-heap-mb` |
| Stress: average FPS, worst scenario | >= 50 | `--min-fps` |
| Stress: frame time p95 | <= 33.4 ms | `--max-frame-p95-ms` |
| Stress: dropped frames (slower than 2 vsyncs) | <= 10 % | `--max-dropped-pct` |
| Stress: DOM nodes after the 10k-row list | <= 100000 | `--max-dom-nodes` |
| API: request latency p95 | <= 500 ms | `--p95-ms` |
| API: non-2xx responses | <= 1 % | `--max-error-pct` |
| API: faults handled gracefully | 100 % | |
| API: time until the user sees an error (p95) | <= 5000 ms | `--max-feedback-ms` |

The CWV thresholds are Google's "good" ranges, evaluated at the 75th percentile like the official assessment.
The stress DOM-node limit is deliberately loose because the harness list is not virtualized (about 7 nodes per row); lower it for your own app.

**About TTI:** it is not a browser-native metric and Lighthouse dropped it in v10. This suite estimates it with the classic rule
"first moment after FCP followed by a 5-second window with no long task" (`--tti-quiet-ms`). Treat it as an approximation.

## Prerequisites and setup

```bash
cd benchmark/frontend
npm install                       # Playwright (and optionally Lighthouse)
npx playwright install chromium   # one-time browser download
# Linux servers / containers may also need system libraries:
npx playwright install-deps chromium
```

Node.js 18 or newer. Lighthouse is only needed for `--lighthouse` (it is an optional dependency; the script calls `npx lighthouse`).

Without Playwright installed the scripts still run, but print synthetic numbers labelled `"mode": "mock"`.

## Configuration

| Setting | Env var | Flag |
|---|---|---|
| Page to test | `FRONTEND_URL` | `--url` |
| API base for the timing test (if different from the page origin; needs CORS) | `FRONTEND_API_URL` | `--api-url` |
| Results folder | `RESULTS_DIR` | `--output` |

Values come from `benchmark/.env` (copy `../.env.example`), the environment, or flags (flags win).

How the target is chosen: with a reachable `--url` the test is **live**. With no reachable URL the scripts measure the
**built-in demo site** with real Chromium (reported as `"mode": "mock"`, since it is not your app) and, if Playwright
is missing, fall back to synthetic numbers. `--live` turns these fallbacks off and fails instead.

Useful flags: `--iterations`, `--device mobile`, `--network 4g|slow4g|3g`, `--cpu-slowdown 4`, `--headed`.
Run any script with `--help` for the full list.

## How to run

```bash
# Try everything without a site of your own (built-in demo, ~1 minute)
npm run mock

# Core Web Vitals against your site
node test_core_web_vitals.js --url http://localhost:3000 --iterations 5
node test_core_web_vitals.js --url https://staging.example.com --device mobile --network 4g --cpu-slowdown 4
node test_core_web_vitals.js --url http://localhost:3000 --lighthouse           # adds Lighthouse score + audits

# Rendering stress (built-in harness; pass --url to stress any page by scrolling / clicking)
node test_rendering_stress.js --list-size 20000 --update-cells 4000 --updates-per-frame 1500
node test_rendering_stress.js --include-naive                                   # compare with a naive full re-render
node test_rendering_stress.js --url http://localhost:3000 --click-selector "button.add-to-cart" --clicks 100

# API client timing + error handling
node test_api_client_latency.js --url http://localhost:3000 --endpoints "/api/items,/api/users/1" --iterations 100 --concurrency 6
node test_api_client_latency.js --url http://localhost:3000/dashboard --ok-selector "table tbody tr" --error-selector "[role=alert]"

# Whole domain
npm test
```

### WeatherGPT target example (M4 Cloudflare Pages UI)

```bash
node test_core_web_vitals.js --url https://your-pages-url.pages.dev --device mobile --network 4g --cpu-slowdown 4 --iterations 5
node test_api_client_latency.js --url https://your-pages-url.pages.dev --endpoints "/api/weather?location=IN-TS-HYD,/api/alerts,/api/locations,/health" --ok-selector "[data-testid=weather-card]" --error-selector "[role=alert]"
```

### Making the error-handling test work with your app

The fault test reloads your page (or clicks `--trigger-selector`) while requests matching `--api-pattern`
(default `**/api/**`) are broken, then checks three things: no uncaught exception, a visible error message
(`--error-selector`), and recovery once the fault is removed (`--ok-selector` becomes visible again).
Set these selectors to match your UI. The `offline` fault needs `--trigger-selector` (a page cannot be reloaded while
offline) and is reported as `SKIP` without it. Skipped faults do not count against the app.

### Built-in demo site

```bash
node demo_site.js 3000                      # then use --url http://localhost:3000
```

Useful for sanity-checking the tooling: `/?cls=1` adds a late banner (measurable layout shift), `/?busy=400` blocks the
main thread for 400 ms (TBT should read about 350 ms), `/stress` is the stress harness, `/app` is the API-client demo.

## Reading the results

Each script prints a summary table and writes `benchmark/results/frontend_<test>_<timestamp>.json` plus a row in `results/all_results.csv`.

```bash
python ../shared/report_generator.py --domain frontend      # -> results/report.md, report.html, report.json
```

Exit code is `0` when every check passes and `1` otherwise (`2` for a harness error), so the scripts work in CI.

## Tips for stable numbers

* Run on an otherwise idle machine; use several `--iterations` and look at p75 / p95, not single runs.
* Headless Chromium uses software rendering: FPS results are good for comparing builds, not for absolute device claims. Use `--cpu-slowdown 4` to approximate a mid-range phone.
* Local servers have almost no latency: add `--network 4g` for numbers closer to real users.
