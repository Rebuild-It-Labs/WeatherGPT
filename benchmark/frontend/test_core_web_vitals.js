#!/usr/bin/env node
'use strict';
/**
 * Core Web Vitals benchmark: LCP, CLS, FCP, TTI (+ TTFB, TBT, DOM node count, JS heap).
 *
 * Drives real Chromium through Playwright, N cold page loads (fresh browser context each run), and collects
 * metrics with PerformanceObservers + the Chrome DevTools Protocol. Pass/fail uses the 75th percentile, the same
 * convention as Google's Core Web Vitals assessment.
 *
 *   TTI is not a native browser metric (Lighthouse removed it in v10), so it is estimated with the classic
 *   "5-second quiet window after FCP with no long task" rule. TBT is the sum of long-task time above 50 ms.
 *
 * Optional: --lighthouse runs the Lighthouse CLI once and adds its performance score / audits to the result.
 *
 * Target selection
 *   --url <page>   live run against your site
 *   (no reachable --url) -> runs against the built-in demo site (mode "mock"), or, if Playwright is missing,
 *   produces synthetic numbers (mode "mock").   --live disables these fallbacks.
 *
 * Examples
 *   node test_core_web_vitals.js --mock
 *   node test_core_web_vitals.js --url http://localhost:3000 --iterations 5 --device mobile --network 4g --cpu-slowdown 4
 *   node test_core_web_vitals.js --url "http://localhost:3000/?cls=1"          # demo with layout shift
 */
const { spawnSync } = require('child_process');
const L = require('../shared/logger.js');
const { startDemoServer } = require('./demo_site.js');

const DOMAIN = 'frontend';
const TEST_NAME = 'core_web_vitals';
const NETWORK = { // CDP Network.emulateNetworkConditions (throughput in bytes/s)
  none: null,
  '4g': { offline: false, latency: 40, downloadThroughput: (9 * 1024 * 1024) / 8, uploadThroughput: (9 * 1024 * 1024) / 8 },
  slow4g: { offline: false, latency: 150, downloadThroughput: (1.6 * 1024 * 1024) / 8, uploadThroughput: (750 * 1024) / 8 },
  '3g': { offline: false, latency: 300, downloadThroughput: (500 * 1024) / 8, uploadThroughput: (500 * 1024) / 8 },
};

const args = L.parseArgs({
  url: { type: 'string', default: process.env.FRONTEND_URL || 'http://localhost:3000', help: 'Page to measure (env: FRONTEND_URL)' },
  iterations: { type: 'number', default: 5, help: 'Number of cold page loads' },
  concurrency: { type: 'number', default: 1, help: 'Parallel page loads (keep 1 for stable numbers)' },
  device: { type: 'string', default: 'desktop', help: 'desktop | mobile (Pixel 5 emulation)' },
  network: { type: 'string', default: 'none', help: 'none | 4g | slow4g | 3g' },
  'cpu-slowdown': { type: 'number', default: 1, help: 'CPU throttling factor (Lighthouse mobile uses 4)' },
  'tti-quiet-ms': { type: 'number', default: 5000, help: 'Quiet window (no long tasks) that defines TTI' },
  'settle-ms': { type: 'number', default: 1500, help: 'Extra wait after load so late LCP / layout shifts are captured' },
  lighthouse: { type: 'boolean', default: false, help: 'Also run the Lighthouse CLI once (needs `npx lighthouse`)' },
  headed: { type: 'boolean', default: false, help: 'Show the browser window' },
  'lcp-ms': { type: 'number', default: 2500, help: 'Pass threshold: LCP p75 (good <= 2500 ms)' },
  'cls': { type: 'number', default: 0.1, help: 'Pass threshold: CLS p75 (good <= 0.1)' },
  'fcp-ms': { type: 'number', default: 1800, help: 'Pass threshold: FCP p75 (good <= 1800 ms)' },
  'tti-ms': { type: 'number', default: 3800, help: 'Pass threshold: TTI p75 (good <= 3800 ms)' },
  'tbt-ms': { type: 'number', default: 200, help: 'Pass threshold: TBT p75 (good <= 200 ms)' },
  'max-dom-nodes': { type: 'number', default: 1500, help: 'Pass threshold: DOM node count' },
  'max-heap-mb': { type: 'number', default: 100, help: 'Pass threshold: JS heap used (MB)' },
}, process.argv.slice(2), 'Core Web Vitals benchmark (LCP, CLS, FCP, TTI) with Playwright/Chromium.');

// Installed in every page before any script runs.
const INIT_SCRIPT = () => {
  window.__vitals = { lcp: 0, fcp: 0, shifts: [], longtasks: [] };
  const obs = (type, cb) => { try { new PerformanceObserver((l) => l.getEntries().forEach(cb)).observe({ type, buffered: true }); } catch (e) { /* unsupported */ } };
  obs('largest-contentful-paint', (e) => { window.__vitals.lcp = e.renderTime || e.loadTime || e.startTime; });
  obs('paint', (e) => { if (e.name === 'first-contentful-paint') window.__vitals.fcp = e.startTime; });
  obs('layout-shift', (e) => { if (!e.hadRecentInput) window.__vitals.shifts.push([e.startTime, e.value]); });
  obs('longtask', (e) => window.__vitals.longtasks.push([e.startTime, e.duration]));
};

/** CLS = largest "session window" (shifts < 1 s apart, window <= 5 s) - the official definition. */
function computeCls(shifts) {
  let best = 0, cur = 0, winStart = 0, last = 0;
  for (const [t, v] of shifts) {
    if (cur && t - last < 1000 && t - winStart < 5000) cur += v;
    else { cur = v; winStart = t; }
    last = t;
    best = Math.max(best, cur);
  }
  return best;
}

/** Lighthouse-style TTI estimate: first moment after FCP followed by `quiet` ms without a long task. */
function computeTti(fcp, tasks, quiet) {
  let tti = fcp;
  for (const [start, dur] of tasks.filter(([s, d]) => s + d > fcp).sort((a, b) => a[0] - b[0])) {
    if (start - tti >= quiet) break;
    tti = Math.max(tti, start + dur);
  }
  return tti;
}

async function measureOnce(browser, pw, url, opts) {
  const ctxOpts = opts.device === 'mobile' ? { ...pw.devices['Pixel 5'] } : { viewport: { width: 1350, height: 940 } };
  const context = await browser.newContext(ctxOpts);
  const page = await context.newPage();
  await page.addInitScript(INIT_SCRIPT);
  const cdp = await context.newCDPSession(page);
  await cdp.send('Performance.enable');
  if (NETWORK[opts.network]) await cdp.send('Network.emulateNetworkConditions', NETWORK[opts.network]);
  if (opts.cpuSlowdown > 1) await cdp.send('Emulation.setCPUThrottlingRate', { rate: opts.cpuSlowdown });
  let bytes = 0, requests = 0;
  page.on('response', async (r) => { requests++; try { bytes += (await r.body()).length; } catch { /* redirects etc. */ } });
  try {
    await page.goto(url, { waitUntil: 'load', timeout: 60000 });
    await page.waitForLoadState('networkidle', { timeout: 30000 }).catch(() => {});
    await page.waitForTimeout(opts.settleMs);
    // Wait until a full quiet window has elapsed after the last long task (needed to call TTI).
    for (let i = 0; i < 60; i++) {
      const v = await page.evaluate(() => ({ now: performance.now(), fcp: window.__vitals.fcp, lt: window.__vitals.longtasks }));
      const tti = computeTti(v.fcp, v.lt, opts.ttiQuiet);
      const wait = tti + opts.ttiQuiet - v.now;
      if (wait <= 0) break;
      await page.waitForTimeout(Math.min(wait + 50, 2000));
    }
    const v = await page.evaluate(() => {
      const nav = performance.getEntriesByType('navigation')[0] || {};
      return { ...window.__vitals, ttfb: nav.responseStart || 0, load: nav.loadEventEnd || 0,
               dom: document.querySelectorAll('*').length };
    });
    const m = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map((x) => [x.name, x.value]));
    const tti = computeTti(v.fcp, v.longtasks, opts.ttiQuiet);
    const tbt = v.longtasks.filter(([s, d]) => s >= v.fcp && s + d <= tti + 1).reduce((a, [, d]) => a + Math.max(0, d - 50), 0);
    return {
      lcp: v.lcp || v.fcp, fcp: v.fcp, cls: computeCls(v.shifts), tti, tbt, ttfb: v.ttfb, load: v.load,
      dom_nodes: Math.max(v.dom, m.Nodes || 0), heap_mb: (m.JSHeapUsedSize || 0) / 1048576,
      transfer_kb: bytes / 1024, requests, long_tasks: v.longtasks.length,
    };
  } finally {
    await context.close();
  }
}

function syntheticRuns(n, seed) {
  const r = L.rng(seed);
  return Array.from({ length: n }, () => {
    const fcp = Math.max(300, r.gauss(900, 120)), lcp = fcp + Math.max(100, r.gauss(700, 150));
    return { lcp, fcp, cls: Math.max(0, r.gauss(0.03, 0.015)), tti: lcp + Math.max(50, r.gauss(900, 250)),
      tbt: Math.max(0, r.gauss(90, 40)), ttfb: Math.max(40, r.gauss(180, 40)), load: lcp + 300,
      dom_nodes: Math.round(r.gauss(850, 20)), heap_mb: Math.max(5, r.gauss(14, 1)), transfer_kb: r.gauss(640, 30),
      requests: 22, long_tasks: Math.round(Math.max(0, r.gauss(3, 1))) };
  });
}

function runLighthouse(url) {
  const res = spawnSync('npx', ['--yes', 'lighthouse', url, '--output=json', '--output-path=stdout', '--quiet',
    '--only-categories=performance', '--chrome-flags=--headless --no-sandbox'], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, timeout: 240000, shell: process.platform === 'win32' });
  if (res.status !== 0) throw new Error((res.stderr || res.error?.message || 'lighthouse failed').split('\n').slice(-3).join(' ').trim());
  const j = JSON.parse(res.stdout);
  const a = j.audits, val = (id) => a[id] && a[id].numericValue;
  return { performance_score: Math.round((j.categories.performance.score || 0) * 100), lcp_ms: val('largest-contentful-paint'),
    fcp_ms: val('first-contentful-paint'), cls: val('cumulative-layout-shift'), tbt_ms: val('total-blocking-time'),
    tti_ms: val('interactive') ?? null, speed_index_ms: val('speed-index'), lighthouse_version: j.lighthouseVersion };
}

async function main() {
  const notes = [];
  const pw = L.tryPlaywright();
  let url = args.url, mode = 'live', demo = null, runs;
  const reachable = !args.mock && (await L.httpProbe(url));

  if (args.mock || !reachable) {
    if (args.live) { console.error(`--live: ${url} is not reachable`); process.exit(2); }
    mode = 'mock';
    if (!args.mock) console.error(`[bench] ${url} not reachable -> falling back to MOCK mode (use --live to force live mode, --mock to silence this)`);
    if (pw && !args.mock) { demo = await startDemoServer(); url = demo.url + '/'; notes.push(`Target not reachable: measured the built-in demo site at ${url} with real Chromium.`); }
    else if (pw && args.mock) { demo = await startDemoServer(); url = demo.url + '/'; notes.push('Mock mode: measured the built-in demo site with real Chromium (not your app).'); }
    else notes.push('Mock mode: Playwright is not installed, so these numbers are synthetic. Run `npm install && npx playwright install chromium` for real measurements.');
  }

  const opts = { device: args.device, network: args.network, cpuSlowdown: args['cpu-slowdown'], ttiQuiet: args['tti-quiet-ms'], settleMs: args['settle-ms'] };
  try {
    if (pw && (mode === 'live' || demo)) {
      const browser = await pw.chromium.launch({ headless: !args.headed });
      runs = [];
      try {
        const pending = Array.from({ length: args.iterations }, (_, i) => i);
        const worker = async () => { while (pending.length) { pending.shift(); runs.push(await measureOnce(browser, pw, url, opts)); } };
        await Promise.all(Array.from({ length: Math.max(1, args.concurrency) }, worker));
      } finally { await browser.close(); }
    } else runs = syntheticRuns(args.iterations, args.seed);
  } finally { if (demo) await demo.close(); }

  let lighthouse = null;
  if (args.lighthouse) {
    try { lighthouse = runLighthouse(url); } catch (e) { notes.push(`Lighthouse skipped: ${e.message}`); }
  }

  const col = (k) => runs.map((r) => r[k]);
  const p75 = (k) => L.percentile(col(k), 75);
  const lcpStats = L.latencyStats(col('lcp'));
  const checks = [
    L.check('LCP p75', p75('lcp'), '<=', args['lcp-ms'], 'ms'),
    L.check('CLS p75', p75('cls'), '<=', args.cls),
    L.check('FCP p75', p75('fcp'), '<=', args['fcp-ms'], 'ms'),
    L.check('TTI p75 (estimated)', p75('tti'), '<=', args['tti-ms'], 'ms'),
    L.check('TBT p75', p75('tbt'), '<=', args['tbt-ms'], 'ms'),
    L.check('DOM nodes (max)', Math.max(...col('dom_nodes')), '<=', args['max-dom-nodes']),
    L.check('JS heap used (max)', Math.max(...col('heap_mb')), '<=', args['max-heap-mb'], 'MB'),
  ];
  const med = (k) => L.percentile(col(k), 50);
  const result = L.makeResult(DOMAIN, TEST_NAME, {
    latency: lcpStats, throughput: runs.length / (col('load').reduce((a, b) => a + b, 0) / 1000 || 1), throughputUnit: 'page loads/s (cumulative load time)',
    mode, checks, notes,
    metrics: {
      runs: runs.length, lcp_ms_p75: p75('lcp'), fcp_ms_p75: p75('fcp'), cls_p75: p75('cls'), tti_ms_p75: p75('tti'),
      tbt_ms_p75: p75('tbt'), ttfb_ms_median: med('ttfb'), load_ms_median: med('load'), dom_nodes_median: med('dom_nodes'),
      js_heap_mb_median: med('heap_mb'), transfer_kb_median: med('transfer_kb'), requests_median: med('requests'),
      long_tasks_median: med('long_tasks'), lighthouse,
    },
    params: { url: mode === 'live' ? url : 'built-in demo / synthetic', iterations: args.iterations, device: args.device,
      network: args.network, cpu_slowdown: args['cpu-slowdown'], tti_quiet_ms: args['tti-quiet-ms'] },
  });
  const out = L.report(result, args.output, args.quiet);
  process.exit(L.exitCode(out));
}

main().catch((e) => { console.error(`[core_web_vitals] ${e.stack || e}`); process.exit(2); });
