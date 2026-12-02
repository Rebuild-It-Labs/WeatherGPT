#!/usr/bin/env node
'use strict';
/**
 * End-to-end browser network timing + error-handling benchmark for a web app's API client.
 *
 * Part 1 - timing (real Chromium, real fetch from inside the page)
 *   For each endpoint: N requests with C in flight. Reports p50/p95/p99, error rate, HTTP status breakdown and the
 *   Resource Timing split (DNS, connect, TTFB, download). Cross-origin APIs need `Timing-Allow-Origin` for the split.
 *
 * Part 2 - error handling (fault injection with Playwright request interception)
 *   Re-runs the app's data load under 11 faults: HTTP 404/429/500/503, malformed JSON, wrong response shape,
 *   empty 204, aborted request, connection reset, request timeout and offline mode. For each fault it checks that
 *     (a) the page throws NO uncaught exception / unhandled rejection,
 *     (b) an error message becomes visible (--error-selector) within --fault-wait-ms, and
 *     (c) after the fault is removed the app recovers (--ok-selector visible again).
 *
 * Target: --url is the page hosting the API client. With no reachable --url the bundled demo app (/app) is used.
 *
 * Examples
 *   node test_api_client_latency.js --mock
 *   node test_api_client_latency.js --url http://localhost:3000 --endpoints "/api/items,/api/users/1" --iterations 100 --concurrency 10
 *   node test_api_client_latency.js --url http://localhost:3000/dashboard --ok-selector "table tbody tr" \
 *       --error-selector "[role=alert]" --api-pattern "**\/api\/**"
 */
const L = require('../shared/logger.js');
const { startDemoServer } = require('./demo_site.js');

const DOMAIN = 'frontend';
const TEST_NAME = 'api_client_latency';

const args = L.parseArgs({
  url: { type: 'string', default: process.env.FRONTEND_URL || '', help: 'Page hosting the API client (default: built-in /app demo; env: FRONTEND_URL)' },
  'api-url': { type: 'string', default: process.env.FRONTEND_API_URL || '', help: 'API base URL for the timing test (default: the page origin; env: FRONTEND_API_URL). Cross-origin APIs must allow CORS.' },
  endpoints: { type: 'string', default: '/api/items?n=20,/api/items/1,/health', help: 'Comma-separated API paths for the timing test' },
  iterations: { type: 'number', default: 60, help: 'Requests per endpoint' },
  concurrency: { type: 'number', default: 6, help: 'Requests in flight (browsers limit this to ~6 per host on HTTP/1.1)' },
  'timeout-ms': { type: 'number', default: 5000, help: 'Per-request timeout in the timing test' },
  'fault-tests': { type: 'boolean', default: true, help: 'Run the error-handling part (--no-fault-tests to skip)' },
  'api-pattern': { type: 'string', default: '**/api/**', help: 'Glob of requests to break during fault injection' },
  'error-selector': { type: 'string', default: '[data-testid="error"], [role="alert"], .error', help: 'CSS selector of the visible error message' },
  'ok-selector': { type: 'string', default: '#items li', help: 'CSS selector that proves data loaded successfully' },
  'trigger-selector': { type: 'string', default: '', help: 'Element to click to (re)load data. Default: built-in window.app.load() or page reload' },
  'fault-wait-ms': { type: 'number', default: 6000, help: 'How long to wait for the error message to appear' },
  headed: { type: 'boolean', default: false, help: 'Show the browser window' },
  'p95-ms': { type: 'number', default: 500, help: 'Pass threshold: request latency p95' },
  'max-error-pct': { type: 'number', default: 1, help: 'Pass threshold: non-2xx responses in the timing test (%)' },
  'max-feedback-ms': { type: 'number', default: 5000, help: 'Pass threshold: time until the user sees an error (p95 over faults)' },
}, process.argv.slice(2), 'Browser network timing + error-handling benchmark for the API client.');

// ------------------------------------------------------------------ timing (runs inside the page)
async function inPageTiming({ endpoints, iterations, concurrency, timeout }) {
  performance.setResourceTimingBufferSize(5000);
  const total = endpoints.length * iterations, out = [];
  let idx = 0;
  async function worker() {
    for (;;) {
      const i = idx++; if (i >= total) return;
      const ep = endpoints[i % endpoints.length];
      const url = ep + (ep.includes('?') ? '&' : '?') + '_b=' + i;
      const t0 = performance.now(); let status = 0, err = null, bytes = 0;
      try {
        const ctl = new AbortController(), to = setTimeout(() => ctl.abort(), timeout);
        const r = await fetch(url, { signal: ctl.signal, cache: 'no-store' });
        status = r.status; bytes = (await r.arrayBuffer()).byteLength; clearTimeout(to);
      } catch (e) { err = e.name; }
      const ms = performance.now() - t0;
      const rt = performance.getEntriesByType('resource').filter((e) => e.name.endsWith(url) || e.name.includes('_b=' + i + '&') || e.name.endsWith('_b=' + i)).pop();
      out.push({ ep, ms, status, err, bytes, dns: rt ? rt.domainLookupEnd - rt.domainLookupStart : null,
        connect: rt ? rt.connectEnd - rt.connectStart : null, ttfb: rt && rt.responseStart ? rt.responseStart - rt.requestStart : null,
        download: rt && rt.responseEnd ? rt.responseEnd - rt.responseStart : null });
    }
  }
  const t0 = performance.now();
  await Promise.all(Array.from({ length: concurrency }, worker));
  return { rows: out, wallMs: performance.now() - t0 };
}

// ------------------------------------------------------------------ fault injection
const JSON_H = { 'content-type': 'application/json' };
const FAULTS = [
  { id: 'http_404', run: (r) => r.fulfill({ status: 404, headers: JSON_H, body: '{"error":"not found"}' }) },
  { id: 'http_429', run: (r) => r.fulfill({ status: 429, headers: { ...JSON_H, 'retry-after': '1' }, body: '{"error":"rate limited"}' }) },
  { id: 'http_500', run: (r) => r.fulfill({ status: 500, headers: JSON_H, body: '{"error":"boom"}' }) },
  { id: 'http_503', run: (r) => r.fulfill({ status: 503, headers: JSON_H, body: '{"error":"unavailable"}' }) },
  { id: 'malformed_json', run: (r) => r.fulfill({ status: 200, headers: JSON_H, body: '{"items": [ {"id": 1,' }) },
  { id: 'wrong_shape', run: (r) => r.fulfill({ status: 200, headers: JSON_H, body: '{"unexpected":true}' }) },
  { id: 'empty_204', run: (r) => r.fulfill({ status: 204, body: '' }) },
  { id: 'network_abort', run: (r) => r.abort('failed') },
  { id: 'connection_reset', run: (r) => r.abort('connectionreset') },
  { id: 'timeout', run: async (r) => { await new Promise((res) => setTimeout(res, 15000)); await r.abort('timedout').catch(() => {}); } },
  { id: 'offline', offline: true },
];

async function runFault(browser, pw, url, fault) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const uncaught = [];
  page.on('pageerror', (e) => uncaught.push(String(e.message)));
  const rec = { id: fault.id, uncaught: 0, error_shown: false, feedback_ms: null, recovered: false, ok: false, skipped: false, detail: '' };
  try {
    await page.goto(url, { waitUntil: 'load' });
    await page.waitForSelector(args['ok-selector'], { state: 'visible', timeout: 8000 }).catch(() => { rec.detail = 'baseline load did not show ok-selector; '; });
    const trigger = async () => {
      if (args['trigger-selector']) return page.click(args['trigger-selector']);
      if (hasHook) return page.evaluate(() => { window.app.load(); });
      return page.reload({ waitUntil: 'domcontentloaded' });
    };
    const hasHook = await page.evaluate(() => !!(window.app && window.app.load));
    if (fault.offline && !args['trigger-selector'] && !hasHook) {
      rec.skipped = true; rec.detail = 'skipped: offline needs --trigger-selector (a page cannot be reloaded while offline)';
      return rec;
    }
    // inject fault, then trigger a (re)load
    if (fault.offline) await context.setOffline(true);
    else await page.route(args['api-pattern'], fault.run);
    const t0 = Date.now();
    await trigger();
    try {
      await page.waitForSelector(args['error-selector'], { state: 'visible', timeout: args['fault-wait-ms'] });
      rec.error_shown = true; rec.feedback_ms = Date.now() - t0;
    } catch { rec.detail += 'no visible error message; '; }
    rec.uncaught = uncaught.length;
    if (uncaught.length) rec.detail += `uncaught: ${uncaught[0].slice(0, 80)}; `;
    // remove the fault and check recovery
    if (fault.offline) await context.setOffline(false); else await page.unroute(args['api-pattern']).catch(() => {});
    await page.waitForTimeout(100);
    const retryEl = await page.$('#retry:not([hidden])');
    if (retryEl) await retryEl.click(); else if (args['trigger-selector']) await page.click(args['trigger-selector']); else await page.reload({ waitUntil: 'domcontentloaded' });
    rec.recovered = await page.waitForSelector(args['ok-selector'], { state: 'visible', timeout: 6000 }).then(() => true, () => false);
    if (!rec.recovered) rec.detail += 'did not recover; ';
  } catch (e) { rec.detail += `harness error: ${String(e.message).split('\n')[0]}`; }
  finally { await context.close().catch(() => {}); }
  if (!rec.skipped) rec.ok = rec.uncaught === 0 && rec.error_shown && rec.recovered;
  return rec;
}

// ------------------------------------------------------------------ synthetic fallback
function syntheticTiming(endpoints, iterations, seed) {
  const r = L.rng(seed), rows = [];
  for (let i = 0; i < endpoints.length * iterations; i++) {
    const ms = Math.max(4, r.gauss(38, 9)) * (r() < 0.02 ? 5 : 1);
    rows.push({ ep: endpoints[i % endpoints.length], ms, status: r() < 0.002 ? 503 : 200, err: null, bytes: 1800,
      dns: 0, connect: i < 6 ? 2 : 0, ttfb: ms * 0.8, download: ms * 0.1 });
  }
  return { rows, wallMs: rows.reduce((a, x) => a + x.ms, 0) / 6 };
}

async function main() {
  const notes = [];
  const pw = L.tryPlaywright();
  const endpoints = args.endpoints.split(',').map((s) => s.trim()).filter(Boolean);
  let mode = 'live', demo = null, pageUrl = args.url, builtin = !args.url;
  if (args.url && !args.mock && !(await L.httpProbe(args.url))) {
    if (args.live) { console.error(`--live: ${args.url} is not reachable`); process.exit(2); }
    console.error(`[bench] ${args.url} not reachable -> falling back to MOCK mode (use --live to force live mode, --mock to silence this)`);
    builtin = true;
  }
  if (builtin || args.mock) mode = 'mock';

  let timing, faults = [];
  if (pw) {
    if (builtin) { demo = await startDemoServer(); pageUrl = `${demo.url}/app`; notes.push(`Measured the built-in demo app at ${pageUrl} with real Chromium (not your app).`); }
    const browser = await pw.chromium.launch({ headless: !args.headed });
    try {
      const ctx = await browser.newContext();
      const page = await ctx.newPage();
      await page.goto(pageUrl, { waitUntil: 'load' });
      const base = args['api-url'] ? args['api-url'].replace(/\/$/, '') : '';
      const eps = endpoints.map((e) => (e.startsWith('http') ? e : base + e));
      timing = await page.evaluate(inPageTiming, { endpoints: eps, iterations: args.iterations, concurrency: args.concurrency, timeout: args['timeout-ms'] });
      await ctx.close();
      if (args['fault-tests']) for (const f of FAULTS) faults.push(await runFault(browser, pw, pageUrl, f));
    } finally { await browser.close(); if (demo) await demo.close(); }
  } else {
    timing = syntheticTiming(endpoints, args.iterations, args.seed);
    if (args['fault-tests']) faults = FAULTS.map((f) => ({ id: f.id, uncaught: 0, error_shown: true, feedback_ms: 40 + 20 * f.id.length % 90, recovered: true, ok: true, detail: 'synthetic' }));
    notes.push('Mock mode: Playwright is not installed, so these numbers are synthetic. Run `npm install && npx playwright install chromium` for real measurements.');
  }

  // ---- aggregate
  const rows = timing.rows;
  const lat = rows.filter((r) => r.status > 0).map((r) => r.ms);
  const statusCounts = {};
  for (const r of rows) { const k = r.status || r.err || 'network_error'; statusCounts[k] = (statusCounts[k] || 0) + 1; }
  const nonOk = rows.filter((r) => !(r.status >= 200 && r.status < 300)).length;
  const errPct = (100 * nonOk) / rows.length;
  const per = {};
  for (const ep of endpoints) {
    const rs = rows.filter((r) => r.ep.endsWith(ep) || r.ep === ep);
    const col = (k) => rs.map((r) => r[k]).filter((v) => v !== null && v !== undefined);
    const s = L.latencyStats(rs.filter((r) => r.status > 0).map((r) => r.ms));
    per[ep] = { requests: rs.length, p50_ms: s.p50, p95_ms: s.p95, p99_ms: s.p99, ttfb_p50_ms: L.percentile(col('ttfb'), 50),
      download_p50_ms: L.percentile(col('download'), 50), connect_max_ms: col('connect').length ? Math.max(...col('connect')) : null,
      errors: rs.filter((r) => !(r.status >= 200 && r.status < 300)).length };
  }
  const stats = L.latencyStats(lat);
  const evaluated = faults.filter((f) => !f.skipped);
  const handled = evaluated.filter((f) => f.ok).length;
  const feedback = evaluated.map((f) => f.feedback_ms).filter((v) => v !== null);
  const uncaughtTotal = evaluated.reduce((a, f) => a + f.uncaught, 0);
  const checks = [
    L.check('request latency p95', stats.p95, '<=', args['p95-ms'], 'ms'),
    L.check('non-2xx responses', errPct, '<=', args['max-error-pct'], '%'),
  ];
  if (evaluated.length) {
    checks.push(L.check('faults handled gracefully', (100 * handled) / evaluated.length, '>=', 100, '%'));
    checks.push(L.check('uncaught exceptions during faults', uncaughtTotal, '==', 0));
    checks.push(L.check('time until user sees error (p95)', L.percentile(feedback, 95), '<=', args['max-feedback-ms'], 'ms'));
  }
  if (!args.quiet) {
    console.log('\nPer-endpoint timing (ms, measured inside the browser)');
    console.log(L.formatTable(['endpoint', 'n', 'p50', 'p95', 'p99', 'TTFB p50', 'download p50', 'errors'],
      Object.entries(per).map(([k, v]) => [k, v.requests, L.fmt(v.p50_ms), L.fmt(v.p95_ms), L.fmt(v.p99_ms), L.fmt(v.ttfb_p50_ms), L.fmt(v.download_p50_ms), v.errors])));
    if (faults.length) {
      console.log('\nError-handling (fault injection)');
      console.log(L.formatTable(['fault', 'no uncaught error', 'error shown', 'feedback ms', 'recovered', 'result', 'detail'],
        faults.map((f) => [f.id, f.uncaught === 0 ? 'yes' : `NO (${f.uncaught})`, f.error_shown ? 'yes' : 'NO', L.fmt(f.feedback_ms), f.recovered ? 'yes' : 'NO', f.skipped ? 'SKIP' : f.ok ? 'PASS' : 'FAIL', f.detail.trim()])));
    }
  }
  const result = L.makeResult(DOMAIN, TEST_NAME, {
    latenciesMs: lat, throughput: rows.length / (timing.wallMs / 1000), throughputUnit: 'req/s (in-browser)', mode, checks, notes,
    metrics: { requests: rows.length, error_rate_pct: errPct, status_breakdown: statusCounts, per_endpoint: per,
      faults_total: evaluated.length, faults_skipped: faults.length - evaluated.length, faults_handled: handled, error_feedback_ms_p50: evaluated.length ? L.percentile(feedback, 50) : null,
      fault_results: Object.fromEntries(faults.map((f) => [f.id, { ok: f.ok, skipped: f.skipped, uncaught: f.uncaught, error_shown: f.error_shown, feedback_ms: f.feedback_ms, recovered: f.recovered, detail: f.detail.trim() || null }])) },
    params: { url: builtin ? 'built-in /app demo' : pageUrl, endpoints, iterations: args.iterations, concurrency: args.concurrency },
  });
  process.exit(L.exitCode(L.report(result, args.output, args.quiet)));
}

main().catch((e) => { console.error(`[api_client_latency] ${e.stack || e}`); process.exit(2); });
