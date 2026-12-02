#!/usr/bin/env node
'use strict';
/**
 * UI rendering stress test: large lists, rapid state updates and FPS drops.
 *
 * Built-in scenarios (run against the bundled /stress harness page, or any page that exposes the same
 * `window.__stress` API - see demo_site.js):
 *   large_list       render N rows in one go, then scroll through them frame by frame
 *   rapid_updates    change many cells on every animation frame (efficient per-cell diffing)
 *   rapid_updates_naive   (opt-in: --include-naive) same load with full innerHTML re-render: shows the "bad pattern" cost
 * Generic scenarios for ANY --url:
 *   page_scroll      scroll the page top to bottom, one step per frame
 *   interaction      (when --click-selector is given) click an element N times
 *
 * Per scenario: average FPS, frame-time p50/p95/p99/max, dropped-frame %, long tasks, DOM nodes, JS heap growth.
 *
 * Examples
 *   node test_rendering_stress.js --mock
 *   node test_rendering_stress.js --list-size 20000 --update-cells 4000 --updates-per-frame 1500
 *   node test_rendering_stress.js --url http://localhost:3000 --click-selector "button.add-to-cart" --clicks 100
 *   node test_rendering_stress.js --device mobile --cpu-slowdown 4
 */
const L = require('../shared/logger.js');
const { startDemoServer } = require('./demo_site.js');

const DOMAIN = 'frontend';
const TEST_NAME = 'rendering_stress';
const FRAME_BUDGET_MS = 1000 / 60;

const args = L.parseArgs({
  url: { type: 'string', default: process.env.FRONTEND_URL || '', help: 'Page to stress (default: built-in /stress harness; env: FRONTEND_URL)' },
  iterations: { type: 'number', default: 1, help: 'Repeat the whole scenario set N times' },
  concurrency: { type: 'number', default: 1, help: 'Unused (single browser tab); kept for CLI consistency' },
  device: { type: 'string', default: 'desktop', help: 'desktop | mobile (Pixel 5 emulation)' },
  'cpu-slowdown': { type: 'number', default: 1, help: 'CPU throttling factor (4 approximates a mid-range phone)' },
  'list-size': { type: 'number', default: 10000, help: 'Rows for the large_list scenario' },
  'update-cells': { type: 'number', default: 2000, help: 'Cells in the rapid_updates scenarios' },
  'updates-per-frame': { type: 'number', default: 500, help: 'Cells mutated every frame' },
  'scenario-seconds': { type: 'number', default: 3, help: 'Duration of the update scenarios' },
  'include-naive': { type: 'boolean', default: false, help: 'Also run the naive full re-render scenario (expected to be slow)' },
  'click-selector': { type: 'string', default: '', help: 'Generic mode: element to click repeatedly' },
  clicks: { type: 'number', default: 50, help: 'Generic mode: number of clicks' },
  headed: { type: 'boolean', default: false, help: 'Show the browser window' },
  'min-fps': { type: 'number', default: 50, help: 'Pass threshold: average FPS of the worst scenario' },
  'max-frame-p95-ms': { type: 'number', default: 33.4, help: 'Pass threshold: p95 frame time of the worst scenario' },
  'max-dropped-pct': { type: 'number', default: 10, help: 'Pass threshold: frames slower than 2 vsyncs (%)' },
  'max-render-ms': { type: 'number', default: 1500, help: 'Pass threshold: blocking time to render the large list' },
  'max-dom-nodes': { type: 'number', default: 100000, help: 'Pass threshold: DOM nodes after the large list (a non-virtualized 10k-row list is ~70k nodes; lower this once you virtualize)' },
  'max-heap-growth-mb': { type: 'number', default: 50, help: 'Pass threshold: JS heap growth across a scenario' },
}, process.argv.slice(2), 'UI rendering stress test: large lists, rapid state updates, FPS drops.');

const INIT_SCRIPT = () => {
  window.__errors = [];
  window.addEventListener('error', (e) => window.__errors.push(String(e.message)));
  window.addEventListener('unhandledrejection', (e) => window.__errors.push('unhandledrejection: ' + String(e.reason)));
  window.__lt = { n: 0, total: 0 };
  try { new PerformanceObserver((l) => l.getEntries().forEach((e) => { window.__lt.n++; window.__lt.total += e.duration; })).observe({ type: 'longtask', buffered: true }); } catch (e) { /* unsupported */ }
  window.__fps = {
    frames: [], running: false, last: 0,
    start() { this.frames = []; this.running = true; this.last = 0; const tick = (t) => { if (!this.running) return; if (this.last) this.frames.push(t - this.last); this.last = t; requestAnimationFrame(tick); }; requestAnimationFrame(tick); },
    stop() { this.running = false; return this.frames; },
  };
};

function frameStats(frames) {
  if (frames.length < 2) return { frames: frames.length, avg_fps: null, p50: null, p95: null, p99: null, max: null, dropped_pct: null };
  const mean = frames.reduce((a, b) => a + b, 0) / frames.length;
  const s = L.latencyStats(frames);
  return { frames: frames.length, avg_fps: 1000 / mean, p50: s.p50, p95: s.p95, p99: s.p99, max: s.max,
    dropped_pct: (100 * frames.filter((d) => d > 2 * FRAME_BUDGET_MS).length) / frames.length };
}

async function heapMb(cdp) {
  await cdp.send('HeapProfiler.collectGarbage').catch(() => {});
  const m = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map((x) => [x.name, x.value]));
  return { heap: (m.JSHeapUsedSize || 0) / 1048576, nodes: m.Nodes || 0 };
}

/** Run `action` while sampling frames; returns the scenario record. */
async function runScenario(page, cdp, name, action) {
  const before = await heapMb(cdp);
  await page.evaluate(() => { window.__lt.n = 0; window.__lt.total = 0; window.__fps.start(); });
  const t0 = Date.now();
  let extra = {};
  try { extra = (await action()) || {}; } catch (e) { extra = { error: String(e.message || e) }; }
  const frames = await page.evaluate(() => window.__fps.stop());
  const lt = await page.evaluate(() => ({ ...window.__lt }));
  const after = await heapMb(cdp);
  const dom = await page.evaluate(() => document.querySelectorAll('*').length);
  return { name, duration_s: (Date.now() - t0) / 1000, ...frameStats(frames), long_tasks: lt.n, long_task_ms: lt.total,
    dom_nodes: Math.max(dom, after.nodes), heap_growth_mb: after.heap - before.heap, frames_raw: frames, ...extra };
}

async function liveScenarios(pw, browser, baseUrl, builtin) {
  const context = await browser.newContext(args.device === 'mobile' ? { ...pw.devices['Pixel 5'] } : { viewport: { width: 1350, height: 940 } });
  const page = await context.newPage();
  await page.addInitScript(INIT_SCRIPT);
  const cdp = await context.newCDPSession(page);
  await cdp.send('Performance.enable');
  if (args['cpu-slowdown'] > 1) await cdp.send('Emulation.setCPUThrottlingRate', { rate: args['cpu-slowdown'] });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message)));
  await page.goto(builtin ? `${baseUrl}/stress` : baseUrl, { waitUntil: 'load' });
  await page.waitForTimeout(300);
  const hasApi = await page.evaluate(() => !!(window.__stress && window.__stress.renderList));
  const out = [];
  const secs = args['scenario-seconds'];

  if (hasApi) {
    out.push(await runScenario(page, cdp, 'large_list', async () => {
      const renderMs = await page.evaluate((n) => window.__stress.renderList(n), args['list-size']);
      await page.evaluate(() => window.__stress.scrollAll(150, 600));
      return { render_ms: renderMs };
    }));
    out.push(await runScenario(page, cdp, 'rapid_updates', async () => {
      await page.evaluate(([c, p]) => window.__stress.startUpdates(c, p, 'diff'), [args['update-cells'], args['updates-per-frame']]);
      await page.waitForTimeout(secs * 1000);
      await page.evaluate(() => window.__stress.stopUpdates());
    }));
    if (args['include-naive']) {
      out.push(await runScenario(page, cdp, 'rapid_updates_naive', async () => {
        await page.evaluate(([c, p]) => window.__stress.startUpdates(c, p, 'naive'), [args['update-cells'], args['updates-per-frame']]);
        await page.waitForTimeout(secs * 1000);
        await page.evaluate(() => window.__stress.stopUpdates());
      }));
    }
  } else {
    out.push({ note: 'Page does not expose window.__stress: running generic scenarios only.' });
  }

  out.push(await runScenario(page, cdp, 'page_scroll', async () => {
    const scrollable = await page.evaluate(() => document.documentElement.scrollHeight - innerHeight);
    if (scrollable < 50) return { skipped: 'page is not scrollable' };
    await page.evaluate(() => new Promise((res) => { let i = 0; (function s() { scrollBy(0, 40); if (++i < 120) requestAnimationFrame(s); else res(); })(); }));
  }));
  if (args['click-selector']) {
    out.push(await runScenario(page, cdp, 'interaction', async () => {
      for (let i = 0; i < args.clicks; i++) { await page.click(args['click-selector'], { timeout: 5000 }); await page.waitForTimeout(20); }
    }));
  }
  const errors = [...pageErrors, ...(await page.evaluate(() => window.__errors))];
  await context.close();
  return { scenarios: out.filter((s) => s.name), notes: out.filter((s) => s.note).map((s) => s.note), errors };
}

function syntheticScenarios(seed) {
  const r = L.rng(seed);
  const mk = (name, mean, extra = {}) => {
    const frames = Array.from({ length: 180 }, () => Math.max(8, r.gauss(mean, 1.5)) * (r() < 0.03 ? 2.5 : 1));
    return { name, duration_s: 3, ...frameStats(frames), long_tasks: 2, long_task_ms: 120, dom_nodes: 31000, heap_growth_mb: 8, frames_raw: frames, ...extra };
  };
  return { scenarios: [mk('large_list', 17.2, { render_ms: 420 }), mk('rapid_updates', 16.9), mk('page_scroll', 16.7)], notes: [], errors: [] };
}

async function main() {
  const notes = [];
  const pw = L.tryPlaywright();
  let mode = 'live', demo = null, base = args.url, builtin = !args.url;
  if (args.url && !args.mock && !(await L.httpProbe(args.url))) {
    if (args.live) { console.error(`--live: ${args.url} is not reachable`); process.exit(2); }
    console.error(`[bench] ${args.url} not reachable -> falling back to MOCK mode (use --live to force live mode, --mock to silence this)`);
    base = ''; builtin = true; mode = 'mock';
  }
  if (args.mock) mode = 'mock';
  if (builtin && mode === 'live') mode = 'mock'; // built-in harness is a synthetic target

  const all = [];
  let errors = [];
  if (pw) {
    if (builtin) { demo = await startDemoServer(); base = demo.url; notes.push(`Measured the built-in stress harness at ${base} with real Chromium (not your app).`); }
    const browser = await pw.chromium.launch({ headless: !args.headed, args: ['--enable-precise-memory-info'] });
    try {
      for (let i = 0; i < args.iterations; i++) {
        const res = await liveScenarios(pw, browser, base, builtin);
        all.push(...res.scenarios); errors.push(...res.errors); notes.push(...res.notes);
      }
    } finally { await browser.close(); if (demo) await demo.close(); }
  } else {
    const res = syntheticScenarios(args.seed); all.push(...res.scenarios);
    notes.push('Mock mode: Playwright is not installed, so these numbers are synthetic. Run `npm install && npx playwright install chromium` for real measurements.');
  }

  const considered = all.filter((s) => s.avg_fps !== null && s.avg_fps !== undefined && s.name !== 'rapid_updates_naive');
  const worst = (k, dir) => (dir === 'min' ? Math.min(...considered.map((s) => s[k])) : Math.max(...considered.map((s) => s[k])));
  const list = all.find((s) => s.name === 'large_list');
  const pooled = all.flatMap((s) => s.frames_raw || []);
  const checks = [
    L.check('avg FPS (worst scenario)', worst('avg_fps', 'min'), '>=', args['min-fps'], 'fps'),
    L.check('frame time p95 (worst scenario)', worst('p95', 'max'), '<=', args['max-frame-p95-ms'], 'ms'),
    L.check('dropped frames (worst scenario)', worst('dropped_pct', 'max'), '<=', args['max-dropped-pct'], '%'),
    L.check('JS heap growth (worst scenario)', worst('heap_growth_mb', 'max'), '<=', args['max-heap-growth-mb'], 'MB'),
    L.check('uncaught page errors', errors.length, '==', 0),
  ];
  if (list) {
    checks.push(L.check(`large list render (${args['list-size']} rows)`, list.render_ms, '<=', args['max-render-ms'], 'ms'));
    checks.push(L.check('DOM nodes after large list', list.dom_nodes, '<=', args['max-dom-nodes']));
  }
  if (!args.quiet) {
    console.log('\nPer-scenario results');
    console.log(L.formatTable(['scenario', 'frames', 'avg FPS', 'p95 ms', 'p99 ms', 'max ms', 'dropped %', 'long tasks', 'DOM nodes', 'heap +MB'],
      all.map((s) => [s.name, s.frames, L.fmt(s.avg_fps), L.fmt(s.p95), L.fmt(s.p99), L.fmt(s.max), L.fmt(s.dropped_pct), s.long_tasks, s.dom_nodes, L.fmt(s.heap_growth_mb)])));
  }
  if (errors.length) notes.push(`Page errors: ${errors.slice(0, 3).join(' | ')}`);
  const mean = pooled.length ? pooled.reduce((a, b) => a + b, 0) / pooled.length : null;
  const result = L.makeResult(DOMAIN, TEST_NAME, {
    latenciesMs: pooled, throughput: mean ? 1000 / mean : null, throughputUnit: 'fps (avg, all scenarios)', mode, checks, notes,
    metrics: {
      scenarios: Object.fromEntries(all.map((s) => [s.name, { avg_fps: s.avg_fps, frame_p95_ms: s.p95, frame_p99_ms: s.p99, frame_max_ms: s.max,
        dropped_pct: s.dropped_pct, long_tasks: s.long_tasks, long_task_ms: s.long_task_ms, dom_nodes: s.dom_nodes,
        heap_growth_mb: s.heap_growth_mb, render_ms: s.render_ms ?? null, skipped: s.skipped ?? null }])),
      list_size: args['list-size'], update_cells: args['update-cells'], updates_per_frame: args['updates-per-frame'],
    },
    params: { url: builtin ? 'built-in /stress harness' : base, device: args.device, cpu_slowdown: args['cpu-slowdown'], iterations: args.iterations },
  });
  process.exit(L.exitCode(L.report(result, args.output, args.quiet)));
}

main().catch((e) => { console.error(`[rendering_stress] ${e.stack || e}`); process.exit(2); });
